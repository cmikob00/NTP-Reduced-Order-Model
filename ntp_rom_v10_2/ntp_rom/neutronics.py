"""
Multigroup diffusion neutronics for the NTP ROM  (v10, replaces the v3-v9 one-group model)
=========================================================================================
Lineage
  * The finite-volume P1 (diffusion) discretisation, Marshak vacuum boundary
    (extrapolation length 0.7104 lambda_tr) and the analytic bare-cylinder check
    come from rxr.py (C.J. Miko), generalised here to 3 energy groups and to
    slab or cylinder geometry.
  * Cross sections are BUILT from composition (nuclear_data.py + materials.py),
    so HEU and HALEU cores differ through U-238 resonance capture and its Doppler
    broadening, U-238 fast fission and the spectrum.  v9's placeholders
    (k_inf_ref, M^2, alpha_T, b_rho) are gone.

Model
  2-D (r, z) core treated as two coupled 1-D problems (transverse-leakage
  synthesis), iterated to a common k_eff:
     RADIAL  cylinder: fueled core (axially averaged composition) + reflector
             (+ control-drum absorber); the axial leakage enters as a group-wise
             D_g B_z,g^2 term taken from the axial solution.
     AXIAL   slab over the heated length, composition cell-by-cell from the
             thermal-hydraulic state T_fuel(z), T_gas(z), rho_H2(z) and the axial
             fuel loading g(z); the radial leakage enters as D_g B_r,g^2 taken from
             the net radial current at the core/reflector interface (this may be
             negative for the thermal group: reflector return).
  Criticality: control-drum absorption (thermal, in the reflector) is searched
  so that k_eff = 1 at the operating state.  If the drums cannot hold the
  excess reactivity, a uniform core poison is added and FLAGGED.
  Outputs: axial power shape, radial peaking F_r, k_eff(no control),
  energy-deposition split (fuel / moderator / support / upstream), kinetics
  parameters (beta, f238, Lambda) and reactivity coefficients.

What it is NOT: transport, lattice physics or depletion.  Absolute k_eff
carries the cross-section uncertainty; nuclear_data.DataUncertainty exposes it
to the calibration and Sobol studies.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from .nuclear_data import (macroscopic, DataUncertainty, GroupXS, NUCLIDES, E_FISSION_MEV,
                           MU_EN_PER_RHO_ZA05, electron_density, mass_density_g_cc,
                           E_BIRTH_G1)
from .materials import CoreLayout

G = 3
MARSHAK = 2.1312          # extrapolation distance / D  (0.7104 * 3)


# ---------------------------------------------------------------------------
# 1-D multigroup finite-volume eigenvalue solver
# ---------------------------------------------------------------------------
@dataclass
class MGResult:
    k: float
    phi: np.ndarray          # (G, N) cell-average flux (arbitrary norm)
    vol: np.ndarray          # (N,) cell volumes (per unit transverse size)
    leak_left: np.ndarray    # (G,) boundary leakage rates
    leak_right: np.ndarray
    S: np.ndarray            # fission neutron source per cell


class MG1D:
    """
    Diffusion operator  -div(D grad phi_g) + (Sa_g + Srem_g + D_g B_t,g^2) phi_g
                         = chi_g/k S + Srem_{g-1} phi_{g-1}
    on cells with edges `edges` [cm]; geometry 'slab' or 'cyl'.
    No up-scatter, so the eigenproblem reduces to an N x N fission-source matrix.
    """

    def __init__(self, edges: np.ndarray, geometry: str = "slab",
                 left: str = "vacuum", right: str = "vacuum"):
        self.e = np.asarray(edges, float)
        self.N = len(self.e) - 1
        self.dx = np.diff(self.e)
        self.xc = 0.5 * (self.e[:-1] + self.e[1:])
        self.geom = geometry
        if geometry == "cyl":
            self.vol = np.pi * (self.e[1:] ** 2 - self.e[:-1] ** 2)
            self.area = 2.0 * np.pi * self.e
        else:
            self.vol = self.dx.copy()
            self.area = np.ones(self.N + 1)
        self.left, self.right = left, right
        if geometry == "cyl":
            self.left = "reflective"

    def _matrix(self, D, rem):
        """Banded (3, N) matrix for one group; returns (ab, c_left, c_right)."""
        N, dx = self.N, self.dx
        c = np.zeros(N + 1)
        c[1:-1] = self.area[1:-1] / (0.5 * dx[:-1] / D[:-1] + 0.5 * dx[1:] / D[1:])
        cl = cr = 0.0
        if self.left == "vacuum":
            cl = self.area[0] / (0.5 * dx[0] / D[0] + MARSHAK)
        if self.right == "vacuum":
            cr = self.area[-1] / (0.5 * dx[-1] / D[-1] + MARSHAK)
        c[0], c[-1] = cl, cr
        diag = rem * self.vol + c[:-1] + c[1:]
        ab = np.zeros((3, N))
        ab[0, 1:] = -c[1:-1]
        ab[1] = diag
        ab[2, :-1] = -c[1:-1]
        return ab, cl, cr

    def solve(self, D, sa, srem, nsf, chi, DB2) -> MGResult:
        """All arrays (G, N) except chi (G, N) too.  Returns the fundamental mode."""
        N = self.N
        V = self.vol
        Ainv, cls, crs = [], [], []
        I = np.eye(N)
        for g in range(G):
            ab, cl, cr = self._matrix(D[g], sa[g] + srem[g] + DB2[g])
            Ainv.append(solve_banded((1, 1), ab, I))
            cls.append(cl); crs.append(cr)
        # phi_g = T_g s,  s = fission neutron source per cell (absolute, not density)
        T = []
        T0 = Ainv[0] * chi[0][None, :]                     # phi1 = A1^-1 chi1 s
        T.append(T0)
        T1 = Ainv[1] @ (np.diag(chi[1]) + np.diag(srem[0] * V) @ T0)
        T.append(T1)
        T2 = Ainv[2] @ (np.diag(chi[2]) + np.diag(srem[1] * V) @ T1)
        T.append(T2)
        M = sum(np.diag(nsf[g] * V) @ T[g] for g in range(G))
        w, vecs = np.linalg.eig(M)
        i = int(np.argmax(w.real))
        k = float(w[i].real)
        s = np.abs(vecs[:, i].real)
        s /= s.sum()
        phi = np.array([T[g] @ s for g in range(G)]) / k
        ll = np.array([cls[g] * phi[g, 0] for g in range(G)])
        lr = np.array([crs[g] * phi[g, -1] for g in range(G)])
        return MGResult(k=k, phi=phi, vol=V, leak_left=ll, leak_right=lr,
                        S=(nsf * phi).sum(axis=0) * V)


def _stack(xs_list: List[GroupXS]):
    D = np.array([x.D for x in xs_list]).T
    sa = np.array([x.sig_a for x in xs_list]).T
    sr = np.array([x.sig_rem for x in xs_list]).T
    nsf = np.array([x.nu_sig_f for x in xs_list]).T
    chi = np.array([x.chi for x in xs_list]).T
    return D, sa, sr, nsf, chi


# ---------------------------------------------------------------------------
# Options / results
# ---------------------------------------------------------------------------
@dataclass
class NeutronicsParams:
    n_axial: int = 40
    n_radial_core: int = 24
    n_radial_reflector: int = 12
    control: str = "drums"              # 'drums' (reflector thermal absorber) | 'uniform' | 'none'
    sigma_ctl_max: float = 2.0          # max drum thermal absorption [1/cm]
    synthesis_tol: float = 1e-6
    synthesis_maxit: int = 8
    unc: DataUncertainty = field(default_factory=DataUncertainty)
    mu_gamma_scale: float = 1.0         # multiplier on the gamma energy-absorption coefficient
    E_capture_leaked_MeV: float = 6.0   # capture gamma of neutrons leaking out of the core [ASSUMED]
    # v10.2 radial fuel-loading zoning (Rover/NERVA practice: Finseth 1991, LANL 2021, NP-TIM-92)
    radial_zones: int = 0               # number of equal-area loading rings; 0 = uniform loading
    zoning_step_ratio: Optional[float] = None    # discrete loadings a fixed ratio apart (KIWI-B4E ~1.12)
    zoning_max_multiplier: Optional[float] = None  # peak / mean loading limit (e.g. 600 mg/cc cap)
    zoning_T_ref_K: float = 1500.0      # hot reference state at which the loading is designed [ASSUMED]
    zoning_p_ref_Pa: float = 5.0e6
    zoning_tol: float = 0.003           # design tolerance on zone-average power density
    cells_per_zone: int = 3
    ke_share_G1: float = 0.8            # share of neutron KE lost in G1->G2 removal [ASSUMED]


@dataclass
class EnergySplit:
    """Fractions of total recoverable energy (sum to 1)."""
    fuel: float
    coolant: float
    moderator: float
    support: float
    upstream: float                     # deposited OUTSIDE the core but INTO the propellant before
                                        # the core inlet (reflector, drums, inlet-end structure)
    gamma_escape_prob: float
    neutron_leak_frac: float
    detail: Dict[str, float] = field(default_factory=dict)
    lost: float = 0.0                   # v10.1: leaves the engine (exit-end/through-reflector
                                        # gammas, leaked neutrons) -> never reaches the propellant


@dataclass
class KineticsParams:
    f238: float                         # fraction of fission NEUTRONS from U-238
    Lambda_s: float                     # prompt generation time (unweighted)
    alpha_fuel_per_K: float             # d rho / d T_fuel (uniform), control fixed
    alpha_mod_per_K: float              # d rho / d T_moderator (separate moderator/support)
    alpha_H2_per_kgm3: float            # d rho / d rho_H2 (core-average)
    beta_total: float = 0.0
    lam: Optional[np.ndarray] = None
    beta_i: Optional[np.ndarray] = None


@dataclass
class NeutronicsResult:
    xc: np.ndarray                      # axial cell centres [m]
    shape: np.ndarray                   # axial fission-power shape, mean 1
    phi: np.ndarray                     # (G, Nz) axial flux
    k_eff0: float                       # k with no control
    k_eff: float                        # k at the solved control state (=1)
    control_sigma: float                # drum absorption [1/cm]
    control_mode: str
    rho_excess: float                   # (k0-1)/k0
    peaking: float
    x_peak: float
    radial_peaking: float               # F_r of the fission density
    r_c: np.ndarray                     # radial cell centres [m]
    radial_shape: np.ndarray            # fission density in core cells, area-mean 1
    Br2: np.ndarray                     # radial transverse buckling per group [1/cm^2]
    Bz2: np.ndarray
    T_n_K: float                        # core-average neutron temperature
    energy: Optional[EnergySplit] = None
    kinetics: Optional[KineticsParams] = None
    solved_critical: bool = True
    flags: List[str] = field(default_factory=list)
    spectrum: Optional[np.ndarray] = None   # core-average group flux fractions
    zone_multipliers: Optional[np.ndarray] = None   # v10.2: U loading / mean, per zone (inner->outer)
    zone_edges_m: Optional[np.ndarray] = None
    zone_power: Optional[np.ndarray] = None         # zone-average fission density / core mean


_ZONING_CACHE: Dict[tuple, tuple] = {}     # designed loadings, keyed by hardware + data


# ---------------------------------------------------------------------------
class CoreNeutronics:
    """Coupled radial/axial 3-group diffusion core model (see module docstring)."""

    def __init__(self, layout: CoreLayout, params: Optional[NeutronicsParams] = None,
                 loading: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self.lay = layout
        self.p = params or NeutronicsParams()
        p = self.p
        self.H = layout.length_m * 100.0
        self.R = layout.core_radius_m * 100.0
        self.Rt = self.R + layout.reflector_thickness_m * 100.0
        ez = np.linspace(0.0, self.H, p.n_axial + 1)
        self.ax = MG1D(ez, "slab", "vacuum", "vacuum")
        self.xc = self.ax.xc / 100.0
        self.Z = int(p.radial_zones or 0)
        if self.Z > 0:
            # equal-area loading rings (~equal element count per ring) [ASSUMED layout],
            # each split into cells_per_zone equal-dr cells so the in-zone gradient is resolved
            ze = self.R * np.sqrt(np.arange(self.Z + 1) / self.Z)
            k = max(int(p.cells_per_zone), int(np.ceil(p.n_radial_core / self.Z)))
            ec = np.concatenate([np.linspace(ze[z], ze[z + 1], k + 1)[:-1] for z in range(self.Z)]
                                + [np.array([self.R])])
            self.zone_edges = ze
            self.zone_of_cell = np.repeat(np.arange(self.Z), k)
        else:
            ec = np.linspace(0.0, self.R, p.n_radial_core + 1)
            self.zone_edges = np.array([0.0, self.R])
            self.zone_of_cell = np.zeros(p.n_radial_core, int)
        er = np.concatenate([ec, np.linspace(self.R, self.Rt, p.n_radial_reflector + 1)[1:]])
        self.rad = MG1D(er, "cyl", "reflective", "vacuum")
        self.nc = len(ec) - 1
        self.m_zone = np.ones(max(self.Z, 1))
        self.nodes = np.array([1.0])
        self.C = np.ones((self.nc, 1))
        self._designed = self.Z == 0
        self.zone_design_info: Dict[str, float] = {}
        xi = self.xc / layout.length_m
        self.g = np.ones(p.n_axial) if loading is None else np.asarray(loading(xi), float)
        self.refl = layout.reflector_composition()
        self._last_ctl = None
        self._Bz2 = None
        self._Br2 = None

    # ---- cross sections ---------------------------------------------------
    def _cell_xs(self, T_f, T_gas, rho, unc=None, T_mod=None, m: float = 1.0) -> List[GroupXS]:
        """Axial-cell cross sections; m = radial loading multiplier (U density / mean).
        Self-shielding follows the actual U density (resonance composition scaled)."""
        unc = unc or self.p.unc
        out = []
        for i in range(len(T_f)):
            h = self.lay.homogenized(rho[i], T_f[i], T_gas[i], T_mod)
            comp, rc = dict(h["comp"]), dict(h["resonance_comp"])
            gm = self.g[i] * m
            for nm in ("U235", "U238"):
                if nm in comp:
                    dU = (gm - 1.0) * self.lay.frac["fuel"] * \
                        self.lay.fuel.composition().get(nm, 0.0)
                    comp[nm] += dU
                    rc[nm] = rc.get(nm, 0.0) * gm
            out.append(macroscopic(comp, h["T_fuel"], h["T_mod_eff"], unc, rc))
        return out

    # ---- v10.2 radial zoning ------------------------------------------------
    def _xs_set(self, T_f, T_gas, rho, unc=None, T_mod=None):
        """Cross sections at the loading nodes (one node, m=1, without zoning)."""
        return [self._cell_xs(T_f, T_gas, rho, unc, T_mod, m=float(n)) for n in self.nodes]

    def _set_nodes(self, m_cell: np.ndarray, ratio: float = 1.35):
        """Geometric node grid spanning the cell multipliers; C maps nodes -> cells by
        linear interpolation in ln(m).  Exact when a multiplier sits on a node."""
        lo, hi = float(m_cell.min()), float(m_cell.max())
        if hi / lo < 1.0 + 1e-9:
            self.nodes, self.C = np.array([lo]), np.ones((self.nc, 1))
            return
        n = max(2, int(np.ceil(np.log(hi / lo) / np.log(ratio))) + 1)
        self.nodes = np.exp(np.linspace(np.log(lo), np.log(hi), n))
        ln_n, ln_m = np.log(self.nodes), np.log(m_cell)
        j = np.clip(np.searchsorted(ln_n, ln_m) - 1, 0, n - 2)
        t = (ln_m - ln_n[j]) / (ln_n[j + 1] - ln_n[j])
        C = np.zeros((self.nc, n))
        C[np.arange(self.nc), j] = 1.0 - t
        C[np.arange(self.nc), j + 1] = t
        self.C = C

    def _design_zoning(self, T_mod):
        """
        Design the radial loading once, at a hot reference state, the way the Rover/
        NERVA designers did: iterate zone U densities until the zone-average fission
        density is flat with the control drums at their critical position, holding the
        core U mass fixed (Finseth: "loadings were used to flatten the radial power
        distribution"; NP-TIM-92: MCNP iterated "to meet ... a flat radial power
        distribution").  Optional discrete loading ladder (step ratio) and peak-loading
        cap.  The hardware is then FIXED for every operating state, so off-design
        peaking (part power, other drum angles) is predicted, not re-flattened.
        """
        from .gasprops import gas_state
        p = self.p
        nz = p.n_axial
        Tf = np.full(nz, p.zoning_T_ref_K)
        rho = np.full(nz, gas_state(p.zoning_T_ref_K, p.zoning_p_ref_Pa).rho)
        Vc = self.rad.vol[:self.nc]
        Vz = np.bincount(self.zone_of_cell, Vc, self.Z)
        m = np.ones(self.Z)
        cap = p.zoning_max_multiplier
        self._designed = True                    # so that the internal solves do not recurse
        err, it = 1.0, 0
        sig = None
        for it in range(40):
            self._set_nodes(np.maximum(m[self.zone_of_cell], 1e-3))
            xsn = self._xs_set(Tf, Tf, rho, T_mod=T_mod)
            sig = self._critical_control(xsn, T_mod, sig)
            ra, rr, refl, Bz2, Br2, mats, aux = self._synthesis(xsn, sig[0], sig[1], T_mod)
            fd = (aux["sf_cell"] * rr.phi[:, :self.nc]).sum(axis=0)          # fission / cm^3
            pz = np.bincount(self.zone_of_cell, fd * Vc, self.Z) / Vz
            pz = pz / ((pz @ Vz) / Vz.sum())
            err = float(np.max(np.abs(pz - 1.0)))
            if err < p.zoning_tol:
                break
            m = m * pz ** -0.8
            m = self._cap_and_conserve(m, Vz, cap)                              # U mass conserved
        if p.zoning_step_ratio:
            m = self._quantise(m, Vz, p.zoning_step_ratio, cap)
        self.m_zone = m
        self._set_nodes(m[self.zone_of_cell])
        self.zone_design_info = {"iterations": it + 1, "flatness_at_design": err,
                                 "m_min": float(m.min()), "m_max": float(m.max())}

    def _zoning_key(self, T_mod):
        """Everything the designed loading depends on (hardware + nuclear data)."""
        lay, p = self.lay, self.p
        fz = lambda d: tuple(sorted((k, round(float(v), 12)) for k, v in d.items()))
        return (round(self.R, 6), round(self.H, 6), round(self.Rt, 6), fz(lay.frac),
                fz(lay.fuel.composition()), fz(self.refl), round(float(T_mod), 3),
                repr(p.unc), p.radial_zones, p.zoning_step_ratio, p.zoning_max_multiplier,
                p.zoning_T_ref_K, p.zoning_p_ref_Pa, p.cells_per_zone, p.control, p.sigma_ctl_max,
                tuple(np.round(self.g, 9)), repr(sorted(lay.solid_compositions().items()))[:4000])

    @staticmethod
    def _cap_and_conserve(m, Vz, cap):
        """Rescale to the core U mass; with a peak-loading cap, clip and redistribute
        the excess to the uncapped zones until both hold."""
        m = m * Vz.sum() / (m @ Vz)
        if not cap:
            return m
        for _ in range(50):
            m = np.minimum(m, cap)
            free = m < cap * (1 - 1e-12)
            deficit = Vz.sum() - m @ Vz
            if abs(deficit) < 1e-12 * Vz.sum() or not free.any():
                break
            m[free] *= 1.0 + deficit / (m[free] @ Vz[free])
        return m

    @staticmethod
    def _quantise(m, Vz, r, cap):
        """Round ln(m) to a ladder of step ln(r); the ladder offset keeps the U mass."""
        lr = np.log(r)

        def mass(c):
            q = np.exp(np.round((np.log(m) - c) / lr) * lr + c)
            if cap:
                q = np.minimum(q, cap)
            return q, (q @ Vz) / Vz.sum() - 1.0
        cs = np.linspace(-lr / 2, lr / 2, 201)
        best = min(cs, key=lambda c: abs(mass(c)[1]))
        q, _ = mass(best)
        return CoreNeutronics._cap_and_conserve(q, Vz, cap)

    def _critical_control(self, xsn, T_mod, guess=None):
        """(drum sigma, uniform shim) making k = 1 (control modes as in solve())."""
        p = self.p
        k_of = lambda sc, up=0.0: self._synthesis(xsn, sc, up, T_mod)[0].k
        if p.control == "none" or k_of(0.0) <= 1.0:
            return (0.0, 0.0)
        sc, up = 0.0, 0.0
        if p.control == "drums":
            if k_of(p.sigma_ctl_max) < 1.0:
                return (self._root(lambda x: k_of(x) - 1.0, 0.0, p.sigma_ctl_max,
                                   None if guess is None else guess[0] or None), 0.0)
            sc = p.sigma_ctl_max
        up = self._root(lambda u: k_of(sc, u) - 1.0, 0.0, 1.0, None)
        return (sc, up)

    def _refl_xs(self, sig_ctl: float, T_mod: float, unc=None) -> GroupXS:
        return macroscopic(self.refl, T_mod, T_mod, unc or self.p.unc, extra_thermal_abs=sig_ctl)

    @staticmethod
    def _avg_xs(xs: List[GroupXS], w: np.ndarray) -> Dict[str, np.ndarray]:
        """Flux-weighted (per group) average of the axial cells -> radial core XS."""
        D, sa, sr, nsf, chi = _stack(xs)
        sf = np.array([x.sig_f for x in xs]).T
        out = {}
        for nm, a in (("D", D), ("sa", sa), ("sr", sr), ("nsf", nsf), ("chi", chi), ("sf", sf)):
            out[nm] = (a * w).sum(axis=1) / w.sum(axis=1)
        return out

    # ---- synthesis ---------------------------------------------------------
    def _synthesis(self, xsn, sig_ctl: float, uniform_poison: float, T_mod: float, unc=None):
        """
        Radial/axial synthesis.  xsn: cross sections at the loading nodes (list of
        axial-cell lists).  Radial core cells take node-interpolated, axially flux-
        averaged constants; the axial problem takes radially flux-averaged constants
        (group-wise flux-volume weights on the nodes).  One node = v10.1 behaviour.
        """
        p = self.p
        stk = [_stack(x) for x in xsn]
        nn = len(xsn)
        Nz, Nr = self.ax.N, self.rad.N
        nc = self.nc
        C = self.C
        Vc = self.rad.vol[:nc]
        refl = self._refl_xs(sig_ctl, T_mod, unc)
        wax = np.ones((G, Nz))
        Wn = np.tile((Vc @ C) / Vc.sum(), (G, 1))                 # (G, nn) start: volume weights
        k_old = None
        Bz2, Br2 = self._Bz2, self._Br2

        def axial_eff(Wn):
            out = []
            for f in range(5):
                out.append(sum(Wn[:, n][:, None] * stk[n][f] for n in range(nn)))
            return out
        for _ in range(p.synthesis_maxit):
            D, sa, sr, nsf, chi = axial_eff(Wn)
            sa = sa.copy()
            sa[2] += uniform_poison
            if Bz2 is None:
                Bz2 = (np.pi / (self.H + 2 * MARSHAK * D.mean(axis=1))) ** 2
            # radial problem: node constants, axially flux weighted, interpolated per cell
            av = [self._avg_xs(xsn[n], wax) for n in range(nn)]
            cell = {nm: np.array([av[n][nm] for n in range(nn)]).T @ C.T
                    for nm in ("D", "sa", "sr", "nsf", "chi", "sf")}        # (G, nc)
            cell["sa"] = cell["sa"].copy(); cell["sa"][2] += uniform_poison
            Dr = np.zeros((G, Nr)); sar = np.zeros((G, Nr)); srr = np.zeros((G, Nr))
            nsfr = np.zeros((G, Nr)); chir = np.zeros((G, Nr))
            Dr[:, :nc] = cell["D"]; sar[:, :nc] = cell["sa"]; srr[:, :nc] = cell["sr"]
            nsfr[:, :nc] = cell["nsf"]; chir[:, :nc] = cell["chi"]
            Dr[:, nc:] = refl.D[:, None]; sar[:, nc:] = refl.sig_a[:, None]
            srr[:, nc:] = refl.sig_rem[:, None]; chir[:, nc:] = refl.chi[:, None]
            DB2r = Dr * Bz2[:, None]
            rr = self.rad.solve(Dr, sar, srr, nsfr, chir, DB2r)
            phc = rr.phi[:, :nc]
            src = np.zeros(G)
            src[0] = chir[0, :nc] @ (rr.S[:nc]) / rr.k
            src[1] = chir[1, :nc] @ (rr.S[:nc]) / rr.k + (srr[0, :nc] * phc[0]) @ Vc
            src[2] = (srr[1, :nc] * phc[1]) @ Vc
            loss = ((sar[:, :nc] + srr[:, :nc] + DB2r[:, :nc]) * phc) @ Vc
            leak_r = src - loss
            Br2 = leak_r / ((Dr[:, :nc] * phc) @ Vc)
            # radial flux-volume weights on the loading nodes -> axial constants
            Wn = ((phc * Vc) @ C) / (phc @ Vc)[:, None]
            D, sa, sr, nsf, chi = axial_eff(Wn)
            sa = sa.copy()
            sa[2] += uniform_poison
            DB2a = D * Br2[:, None]
            ra = self.ax.solve(D, sa, sr, nsf, chi, DB2a)
            leak_z = ra.leak_left + ra.leak_right
            Bz2 = leak_z / ((D * ra.phi) @ ra.vol)
            wax = ra.phi
            if k_old is not None and abs(ra.k - k_old) < p.synthesis_tol \
                    and abs(ra.k - rr.k) < 10 * p.synthesis_tol:
                break
            k_old = ra.k
        self._Bz2, self._Br2 = Bz2, Br2
        aux = {"Wn": Wn, "sf_cell": cell["sf"], "D_cell": cell["D"], "sr_cell": cell["sr"]}
        return ra, rr, refl, Bz2, Br2, (D, sa, sr, nsf, chi), aux

    def _blend(self, xsn, Wn) -> List[GroupXS]:
        """Axial-cell GroupXS radially averaged over the loading nodes (group-wise)."""
        if len(xsn) == 1:
            return xsn[0]
        out = []
        for i in range(len(xsn[0])):
            cs = [xsn[n][i] for n in range(len(xsn))]
            w = [Wn[:, n] for n in range(len(xsn))]
            arr = lambda f: sum(wn * getattr(c, f) for wn, c in zip(w, cs))
            dct = lambda f: {k: sum(wn * getattr(c, f).get(k, np.zeros(G)) for wn, c in zip(w, cs))
                             for k in set().union(*[getattr(c, f).keys() for c in cs])}
            wf = np.array([float(wn[1]) for wn in w])
            out.append(GroupXS(D=arr("D"), sig_a=arr("sig_a"), sig_rem=arr("sig_rem"),
                               nu_sig_f=arr("nu_sig_f"), sig_f=arr("sig_f"), chi=arr("chi"),
                               sig_tr=arr("sig_tr"), inv_v=arr("inv_v"),
                               T_n=float(sum(float(wn[2]) * c.T_n for wn, c in zip(w, cs))),
                               nuc_abs=dct("nuc_abs"), nuc_fis=dct("nuc_fis"), nuc_nufis=dct("nuc_nufis"),
                               xi_sig_s={k: float(sum(wf[n] * cs[n].xi_sig_s.get(k, 0.0)
                                                      for n in range(len(cs))))
                                         for k in set().union(*[c.xi_sig_s.keys() for c in cs])}))
        return out

    # ---- public ---------------------------------------------------------------
    def solve(self, T_f: np.ndarray, T_gas: np.ndarray, rho: np.ndarray,
              want_kinetics: bool = False, T_mod: Optional[float] = None) -> NeutronicsResult:
        p = self.p
        T_mod = self.lay.T_moderator_K if T_mod is None else T_mod
        if not self._designed:
            key = self._zoning_key(T_mod)
            hit = _ZONING_CACHE.get(key)
            if hit is not None:
                self.m_zone, self.zone_design_info = hit[0].copy(), dict(hit[1])
                self._set_nodes(self.m_zone[self.zone_of_cell])
                self._designed = True
            else:
                self._design_zoning(T_mod)
                if len(_ZONING_CACHE) > 256:
                    _ZONING_CACHE.clear()
                _ZONING_CACHE[key] = (self.m_zone.copy(), dict(self.zone_design_info))
        xsn = self._xs_set(T_f, T_gas, rho, T_mod=T_mod)
        flags: List[str] = []

        def k_of(sc, up=0.0):
            return self._synthesis(xsn, sc, up, T_mod)[0].k

        ra0 = self._synthesis(xsn, 0.0, 0.0, T_mod)
        k0 = ra0[0].k
        sig_ctl, poison, mode, solved = 0.0, 0.0, p.control, True
        if p.control == "none":
            sol = ra0
        elif k0 <= 1.0:
            flags.append(f"subcritical with control withdrawn (k0={k0:.4f}): "
                         "fuel loading too low for this state; shape from the k0 mode")
            sol, solved = ra0, False
        else:
            if p.control == "drums":
                kmax = k_of(p.sigma_ctl_max)
                if kmax < 1.0:
                    sig_ctl = self._root(lambda s: k_of(s) - 1.0, 0.0, p.sigma_ctl_max,
                                         self._last_ctl)
                    self._last_ctl = sig_ctl
                else:
                    mode = "drums+shim"
                    sig_ctl = p.sigma_ctl_max
                    flags.append(f"drum worth insufficient (k={kmax:.4f} with drums in): "
                                 "uniform in-core shim absorber added (Rover cores carried shim)")
            if p.control == "uniform" or mode == "drums+shim":
                poison = self._root(lambda u: k_of(sig_ctl, u) - 1.0, 0.0, 1.0, None)
            sol = self._synthesis(xsn, sig_ctl, poison, T_mod)
        ra, rr, refl, Bz2, Br2, mats, aux = sol
        D, sa, sr, nsf, chi = mats
        xs = self._blend(xsn, aux["Wn"])
        # axial fission power shape
        sf = np.array([x.sig_f for x in xs]).T
        pz = (sf * ra.phi).sum(axis=0)
        shape = pz / pz.mean()
        ipk = int(np.argmax(shape))
        # radial fission density (core cells)
        pr = (aux["sf_cell"] * rr.phi[:, :self.nc]).sum(axis=0)
        Vc = rr.vol[:self.nc]
        pr_n = pr / ((pr @ Vc) / Vc.sum())
        Vz = np.bincount(self.zone_of_cell, Vc, len(self.m_zone))
        pz = np.bincount(self.zone_of_cell, pr_n * Vc, len(self.m_zone)) / Vz
        spec = (ra.phi @ ra.vol)
        res = NeutronicsResult(
            xc=self.xc, shape=shape, phi=ra.phi, k_eff0=k0, k_eff=ra.k,
            control_sigma=sig_ctl + poison, control_mode=mode,
            rho_excess=(k0 - 1.0) / k0, peaking=float(shape[ipk]), x_peak=float(self.xc[ipk]),
            radial_peaking=float(pr_n.max()), r_c=self.rad.xc[:self.nc] / 100.0,
            radial_shape=pr_n, Br2=Br2, Bz2=Bz2,
            T_n_K=float(np.average([x.T_n for x in xs], weights=ra.phi[2] * ra.vol)),
            solved_critical=solved, flags=flags, spectrum=spec / spec.sum(),
            zone_multipliers=self.m_zone.copy(), zone_edges_m=self.zone_edges / 100.0, zone_power=pz)
        res.energy = self._energy(xs, ra, rr, refl, mats, sig_ctl, poison, aux)
        if want_kinetics:
            res.kinetics = self._kinetics(xs, ra, T_f, T_gas, rho, sig_ctl, poison, T_mod)
        return res

    @staticmethod
    def _root(f, lo, hi, guess):
        if guess is not None and lo < guess < hi:
            a, b = guess * 0.9, guess * 1.1
            fa, fb = f(a), f(b)
            for _ in range(12):
                if abs(fb) < 1e-7 or fb == fa:
                    break
                c = min(max(b - fb * (b - a) / (fb - fa), lo), hi)
                a, fa, b, fb = b, fb, c, f(c)
            if abs(fb) < 1e-6:
                return b
        return brentq(f, lo, hi, xtol=1e-9, rtol=1e-10)

    # ---- energy deposition -------------------------------------------------
    def _energy(self, xs, ra, rr, refl, mats, sig_ctl, poison, aux=None) -> EnergySplit:
        """
        Where the recoverable fission energy is deposited  [DERIVED]:
          fragments + betas          local in the fuel
          prompt/delayed + capture gammas produced in the core: escape probability
                     P = (1-exp(-mu l))/(mu l), l = 4V/S (mean chord), mu from the
                     electron density; the rest is shared by electron density
          neutron KE: by region of slowing down (G1, G2 removal rates); within the
                     core shared by xi*Sigma_s; leaked neutrons -> upstream
          reflector, drums, escaped gammas and leaked neutrons -> UPSTREAM
                     (Rover/NERVA nozzle, reflector and vessel are cooled upstream of
                     the core inlet [ASSUMED for all cards])
        Normalised per fission neutron source in the radial solution.
        """
        lay, p = self.lay, self.p
        nc = self.nc
        V = rr.vol
        phi = rr.phi
        k = rr.k
        # per-unit-height radial balance (core cells averaged composition)
        sf_c, D_c, sr_c = aux["sf_cell"], aux["D_cell"], aux["sr_cell"]     # (G, nc) per radial cell
        fis = (sf_c * phi[:, :nc]) @ V[:nc]
        F = fis.sum()                                       # fissions (core)
        # absorption in core by nuclide (flux-weighted axial averages of N*sigma)
        Wg = ra.phi / ra.phi.sum(axis=1, keepdims=True)
        cap_E_core = 0.0
        nuclides = set().union(*[x.nuc_abs.keys() for x in xs])
        phic_int = phi[:, :nc] @ V[:nc]                     # (G,)
        for nm in nuclides:
            a = np.array([[x.nuc_abs.get(nm, np.zeros(G))[g] for x in xs] for g in range(G)])
            f = np.array([[x.nuc_fis.get(nm, np.zeros(G))[g] for x in xs] for g in range(G)])
            cap = ((a - f) * Wg).sum(axis=1) @ phic_int     # captures (not fissions)
            cap_E_core += cap * NUCLIDES[nm].E_capture_gamma_MeV
        cap_E_core += poison * phic_int[2] * 2.8            # uniform poison (B-10 n,alpha) local
        # reflector absorptions
        phir_int = phi[:, nc:] @ V[nc:]
        abs_ref_nat = (refl.sig_a - np.array([0, 0, sig_ctl])) @ phir_int
        abs_ref_ctl = sig_ctl * phir_int[2]
        E_ref = abs_ref_nat * 6.8 + abs_ref_ctl * 2.8       # Be capture gamma; B-10 (n,alpha)
        # leakage out of the system (axial from both regions, outer radial)
        DB2 = np.zeros((G, rr.phi.shape[1]))
        Dr = np.concatenate([D_c, np.repeat(refl.D[:, None], V.size - nc, 1)], axis=1)
        axial_leak = (Dr * self._Bz2[:, None] * phi) @ V
        outer_leak = rr.leak_right
        leak_n = (axial_leak + outer_leak).sum()
        E_leak = leak_n * p.E_capture_leaked_MeV + \
            ((axial_leak + outer_leak) * np.array([E_BIRTH_G1 / 1e6, 0.05, 0.0])).sum()
        nu_tot = rr.S[:nc].sum() / k                          # neutrons born (per unit height)
        # neutron KE (per fission 4.8 MeV) by slowing-down region
        KE = E_FISSION_MEV["prompt_neutron_KE"] * F
        rem_core = np.array([(sr_c[g] * phi[g, :nc]) @ V[:nc] for g in range(2)])
        rem_ref = np.array([(refl.sig_rem[g] * phi[g, nc:]) @ V[nc:] for g in range(2)])
        w1, w2 = p.ke_share_G1, 1.0 - p.ke_share_G1
        slow_core = w1 * rem_core[0] + w2 * rem_core[1]
        slow_ref = w1 * rem_ref[0] + w2 * rem_ref[1]
        slow_tot = slow_core + slow_ref + 1e-30
        KE_core = KE * slow_core / slow_tot
        KE_ref = KE * slow_ref / slow_tot
        # gammas: produced in core
        Eg_core = F * (E_FISSION_MEV["prompt_gamma"] + E_FISSION_MEV["delayed_gamma"]) + cap_E_core
        # v10.1: first-flight escape for the ACTUAL fission-source distribution in the
        # ACTUAL finite cylinder (exact ray geometry, energy-absorption attenuation),
        # instead of the uniform-source mean-chord formula of v10, and the escaped
        # gammas are followed into the radial reflector (absorbed there -> upstream,
        # transmitted -> lost) or out of the ends (inlet end -> upstream structure,
        # exit end -> nozzle / lost) [geometry DERIVED; end-fate ASSUMED].
        h = lay.homogenized(5.0, 2000.0, 1500.0)              # density-only use
        ne = electron_density(h["comp"]) * 1e24               # electrons / cc
        mu = MU_EN_PER_RHO_ZA05 * p.mu_gamma_scale * ne / (0.5 * N_A_)
        mu_ref = MU_EN_PER_RHO_ZA05 * p.mu_gamma_scale * electron_density(self.refl) * 1e24 / (0.5 * N_A_)
        sf_r = (sf_c * phi[:, :nc]).sum(axis=0) * V[:nc]                    # radial fissions/cell
        sfz = np.array([x.sig_f for x in xs]).T
        sf_z = (sfz * ra.phi).sum(axis=0) * ra.vol                           # axial fissions/cell
        W = np.outer(sf_r, sf_z)
        W = W / W.sum()
        K = self._escape_kernel(mu, mu_ref)                                   # (nc, nz, 4)
        fr = np.einsum("ij,ijk->k", W, K)        # side->reflector, side->through, inlet end, exit end
        P_esc = float(fr.sum())
        chord = 4.0 * (np.pi * self.R ** 2 * self.H) / (2 * np.pi * self.R * self.H + 2 * np.pi * self.R ** 2)
        Eg_dep_core = Eg_core * (1.0 - P_esc)
        # share of core-deposited gammas and KE by region
        sc = lay.solid_compositions()
        e_share, m_share = {}, {}
        tot_e, tot_m = 0.0, 0.0
        for reg in ("fuel", "coat", "support", "moder"):
            if reg in sc and lay.frac.get(reg, 0) > 0:
                e_share[reg] = lay.frac[reg] * electron_density(sc[reg])
                m_share[reg] = lay.frac[reg] * _xi_ss2(sc[reg])
        h_gas = lay.homogenized(5.0, 2000.0, 1500.0)
        NH = h_gas["comp"].get("H", 0.0) - sum(lay.frac.get(r, 0) * sc[r].get("H", 0.0)
                                               for r in sc if r in lay.frac)
        e_share["coolant"] = max(NH, 0.0) * 1.0
        m_share["coolant"] = max(NH, 0.0) * 1.0 * NUCLIDES["H"].sig_p
        tot_e, tot_m = sum(e_share.values()), sum(m_share.values())
        dep = {r: Eg_dep_core * e_share.get(r, 0) / tot_e + KE_core * m_share.get(r, 0) / tot_m
               for r in set(e_share) | set(m_share)}
        dep["fuel"] = dep.get("fuel", 0.0) + dep.pop("coat", 0.0) + \
            F * (E_FISSION_MEV["fragments"] + E_FISSION_MEV["delayed_beta"])
        Eg_refl = Eg_core * fr[0]
        Eg_inlet = Eg_core * fr[2]
        Eg_lost = Eg_core * (fr[1] + fr[3])
        upstream = Eg_refl + Eg_inlet + E_ref + KE_ref
        lost = Eg_lost + E_leak
        total = sum(dep.values()) + upstream + lost
        return EnergySplit(
            fuel=dep.get("fuel", 0.0) / total, coolant=dep.get("coolant", 0.0) / total,
            moderator=dep.get("moder", 0.0) / total, support=dep.get("support", 0.0) / total,
            upstream=upstream / total, gamma_escape_prob=float(P_esc),
            neutron_leak_frac=float(leak_n / nu_tot), lost=lost / total,
            detail=dict(MeV_per_fission=total / F, gamma_core_MeV=Eg_core / F,
                        capture_gamma_core_MeV=cap_E_core / F, reflector_MeV=E_ref / F,
                        leaked_MeV=E_leak / F, KE_reflector_MeV=KE_ref / F,
                        gamma_to_reflector_MeV=Eg_refl / F, gamma_inlet_end_MeV=Eg_inlet / F,
                        gamma_lost_MeV=Eg_lost / F,
                        mean_chord_cm=chord, mu_en_per_cm=mu, mu_en_reflector_per_cm=mu_ref))

    def _escape_kernel(self, mu: float, mu_ref: float, n_mu: int = 16, n_phi: int = 24):
        """
        Energy-weighted first-flight escape fractions from each (radial, axial) core
        cell centre, by fate: [into reflector & absorbed there, through the reflector,
        out of the inlet end (z=0), out of the exit end (z=H)].  Straight-ahead
        energy transport with the energy-absorption coefficient (as v10), exact
        finite-cylinder ray geometry; the reflector is a shell R..Rt of the same height.
        Cached per (mu, mu_ref).  Gauss-Legendre in cos(theta) x midpoint in phi.
        """
        key = (round(mu, 7), round(mu_ref, 7))
        cache = getattr(self, "_esc_cache", None)
        if cache is not None and cache[0] == key:
            return cache[1]
        R, Rt, H = self.R, self.Rt, self.H
        rc = self.rad.xc[:self.nc]
        zc = self.ax.xc
        ct, wt = np.polynomial.legendre.leggauss(n_mu)
        ph = (np.arange(n_phi) + 0.5) * np.pi / n_phi          # symmetric in +-phi
        st = np.sqrt(1.0 - ct ** 2)
        dx = (st[:, None] * np.cos(ph)[None, :]).ravel()
        dy = (st[:, None] * np.sin(ph)[None, :]).ravel()
        dz = np.repeat(ct, n_phi)
        w = np.repeat(wt, n_phi) / (2.0 * n_phi)               # sums to 1
        a = dx ** 2 + dy ** 2
        a_s = np.where(a > 1e-14, a, 1e-14)
        out = np.zeros((rc.size, zc.size, 4))
        for i, r0 in enumerate(rc):
            b = 2.0 * r0 * dx
            tl = (-b + np.sqrt(b * b - 4.0 * a_s * (r0 * r0 - R * R))) / (2.0 * a_s)
            tl = np.where(a > 1e-14, tl, np.inf)
            to = (-b + np.sqrt(b * b - 4.0 * a_s * (r0 * r0 - Rt * Rt))) / (2.0 * a_s)
            to = np.where(a > 1e-14, to, np.inf)
            Z = zc[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                tz = np.where(dz > 0, (H - Z) / np.where(dz > 0, dz, 1.0),
                              np.where(dz < 0, -Z / np.where(dz < 0, dz, -1.0), np.inf))
            side = tl[None, :] < tz
            t = np.minimum(tl[None, :], tz)
            e = np.exp(-mu * t) * w
            s_ref = np.clip(np.minimum(to[None, :], tz) - tl[None, :], 0.0, None)
            absr = 1.0 - np.exp(-mu_ref * s_ref)
            out[i, :, 0] = (e * side * absr).sum(axis=1)
            out[i, :, 1] = (e * side * (1.0 - absr)).sum(axis=1)
            out[i, :, 2] = (e * (~side) * (dz < 0)).sum(axis=1)
            out[i, :, 3] = (e * (~side) * (dz > 0)).sum(axis=1)
        self._esc_cache = (key, out)
        return out

    # ---- kinetics ------------------------------------------------------------
    def _kinetics(self, xs, ra, T_f, T_gas, rho, sig_ctl, poison, T_mod) -> KineticsParams:
        V = ra.vol
        nuf238 = np.array([[x.nuc_nufis.get("U238", np.zeros(G))[g] for x in xs] for g in range(G)])
        nuf_all = np.array([x.nu_sig_f for x in xs]).T
        f238 = float((nuf238 * ra.phi).sum(axis=0) @ V / ((nuf_all * ra.phi).sum(axis=0) @ V))
        inv_v = np.array([x.inv_v for x in xs]).T
        Lam = float((inv_v * ra.phi).sum(axis=0) @ V / ((nuf_all * ra.phi).sum(axis=0) @ V))

        def rho_of(Tf, Tg, rh, Tm):
            x2 = self._xs_set(Tf, Tg, rh, T_mod=Tm)
            k = self._synthesis(x2, sig_ctl, poison, Tm)[0].k
            return (k - 1.0) / k
        dT = 50.0
        aF = (rho_of(T_f + dT, T_gas, rho, T_mod) - rho_of(T_f - dT, T_gas, rho, T_mod)) / (2 * dT)
        aM = (rho_of(T_f, T_gas, rho, T_mod + dT) - rho_of(T_f, T_gas, rho, T_mod - dT)) / (2 * dT)
        e = 0.10
        rbar = float(np.mean(rho))
        aH = (rho_of(T_f, T_gas, rho * (1 + e), T_mod) - rho_of(T_f, T_gas, rho * (1 - e), T_mod)) \
            / (2 * e * rbar)
        from .kinetics import build_groups
        lam, bi = build_groups(f238)
        return KineticsParams(f238=f238, Lambda_s=Lam, alpha_fuel_per_K=float(aF),
                              alpha_mod_per_K=float(aM), alpha_H2_per_kgm3=float(aH),
                              beta_total=float(bi.sum()), lam=lam, beta_i=bi)


N_A_ = 6.02214076e23


def _xi_ss2(comp):
    from .nuclear_data import xi_of_A
    return sum(N * xi_of_A(NUCLIDES[k].A) * NUCLIDES[k].sig_p for k, N in comp.items())


# ---------------------------------------------------------------------------
# Verification against the analytic bare cylinder (from rxr.py)
# ---------------------------------------------------------------------------
def check_bare_cylinder(R_cm=50.0, N=400, sigma_t=1.0, sigma_s=0.9, nu_sigma_f=0.10):
    """
    One-group P1 check from rxr.py: infinite bare cylinder, k vs analytic
    k = nu Sigma_f / (Sigma_a + D B^2), B = 2.405/(R + 0.7104/Sigma_t).
    Solved with the 3-group machinery by putting everything in G1 (chi1 = 1).
    """
    m = MG1D(np.linspace(0, R_cm, N + 1), "cyl", "reflective", "vacuum")
    D = 1.0 / (3.0 * sigma_t)
    sa = sigma_t - sigma_s
    Z = np.zeros((G, N))
    Dg = np.ones((G, N)) * D
    sag = Z.copy(); sag[0] = sa; sag[1:] = 1.0
    nsf = Z.copy(); nsf[0] = nu_sigma_f
    chi = Z.copy(); chi[0] = 1.0
    r = m.solve(Dg, sag, Z, nsf, chi, Z)
    Bg2 = (2.4048255577 / (R_cm + 0.7104 / sigma_t)) ** 2
    k_an = nu_sigma_f / (sa + D * Bg2)
    return r.k, k_an
