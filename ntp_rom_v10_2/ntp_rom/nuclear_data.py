"""
Three-group nuclear data for the NTP ROM neutronics  (new in v10)
================================================================
Purpose
-------
Replace v9's placeholder one-group coefficients (k_inf_ref, M^2, alpha_T, b_rho)
with macroscopic cross sections BUILT from composition, so HEU and HALEU cores
differ for physical reasons (U-238 resonance capture and its Doppler broadening,
U-238 fast fission, spectrum, delayed-neutron mix) rather than through knobs.

Group structure
---------------
    G1  fast        E > 0.821 MeV        fission birth, U-238 fast fission, inelastic
    G2  epithermal  0.625 eV - 0.821 MeV 1/E slowing down, resonance absorption
    G3  thermal     E < 0.625 eV         Maxwellian at the neutron temperature

How each group constant is obtained
-----------------------------------
  G1  constants are birth-spectrum (Watt) averages.  The probability that one
      elastic collision removes a neutron from G1 is computed EXACTLY from
      elastic kinematics (E' uniform on [alpha E, E]) averaged over the Watt
      spectrum above E1.  Inelastic scattering is assumed to remove.
  G2  1/E flux:  sigma_g2 = I / du2  (resonance integral over the lethargy width),
      removal  = xi Sigma_s / du2  (Fermi-age slowing-down result).
      U-238 effective resonance integral: homogeneous narrow-resonance
      self-shielding, I(sigma_0) = I_inf sqrt(sigma_0 / (sigma_0 + sigma_c)),
      with sigma_c chosen to reproduce Lamarsh's homogeneous correlation
      I = 3.9 sigma_0^0.415 b at sigma_0 = 300 b (agreement within 15 % for
      50-6000 b).  Doppler: I(T) = I(300 K) [1 + beta_D (sqrt T - sqrt 300)].
  G3  1/v absorbers Maxwellian-averaged at the hardened neutron temperature
      T_n = T_M [1 + C_h x_s],  x = Sigma_a(kT_M)/(xi Sigma_s), x_s = x/(1 + x/x_max)
      (C_h = 1.8, x_max = 0.5 ASSUMED; the saturation keeps the law from running
      away in heavily loaded HEU cores where x ~ 3).
      Non-1/v (Westcott g) corrections and up-scatter are neglected.

PROVENANCE TAGS (same convention as period_solver.py)
  [LITERATURE]  standard tabulated value (BNL-325 / Mughabghab thermal and
                resonance-integral data; Keepin delayed data).  Standard values,
                but check them against your preferred evaluation before you cite them.
  [APPROX]      fast-group averages estimated from the shape of ENDF/B cross
                sections; the right replacement is a group collapse with
                NJOY/OpenMC.  Each one is an uncertain input in the calibration.
  [DERIVED]     computed here from the tagged numbers.
  [ASSUMED]     modelling choice with no checked source.

Units: microscopic cross sections in barns; number densities in atoms/(barn cm),
so N * sigma is in 1/cm.  Energies in eV unless noted.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict
import numpy as np

N_A = 6.02214076e23
BARN_CM2 = 1.0e-24
AMU_KG = 1.66053907e-27
M_N_KG = 1.67492750e-27
EV_J = 1.602176634e-19

# ---------------------------------------------------------------------------
# Group structure  [ASSUMED: three-group, 0.821 MeV / 0.625 eV boundaries]
# ---------------------------------------------------------------------------
E_TOP = 20.0e6
E1 = 0.821e6            # fast / epithermal boundary [eV]
E2 = 0.625              # epithermal / thermal boundary (Cd cutoff) [eV]
DU2 = float(np.log(E1 / E2))          # lethargy width of G2  [DERIVED] = 14.09
T_REF_XS = 293.6                       # 2200 m/s reference temperature [K]
KB_EV = 8.617333262e-5

# Watt spectrum for U-235 thermal fission  [LITERATURE: a = 0.988 MeV, b = 2.249 /MeV]
WATT_A_MEV = 0.988
WATT_B_PER_MEV = 2.249


def watt(E_eV):
    E = np.asarray(E_eV, float) / 1e6
    return np.exp(-E / WATT_A_MEV) * np.sinh(np.sqrt(WATT_B_PER_MEV * E))


def _grid(lo=1.0e3, hi=E_TOP, n=4000):
    return np.geomspace(lo, hi, n)


_trapz = getattr(np, "trapezoid", None) or np.trapz


def chi_groups() -> np.ndarray:
    """Fraction of fission neutrons born in each group  [DERIVED from Watt]."""
    E = _grid(1.0, E_TOP, 8000)
    w = watt(E)
    tot = _trapz(w, E)
    f1 = _trapz(np.where(E >= E1, w, 0.0), E) / tot
    return np.array([f1, 1.0 - f1, 0.0])


def mean_birth_energy_G1() -> float:
    E = _grid(E1, E_TOP)
    w = watt(E)
    return float(_trapz(w * E, E) / _trapz(w, E))


def elastic_removal_probability(A: float) -> float:
    """
    P(one elastic collision takes a G1 neutron below E1)  [DERIVED].
    Isotropic CM scattering: E' uniform on [alpha E, E], alpha = ((A-1)/(A+1))^2.
    Averaged over the Watt spectrum above E1 (birth-spectrum weighting; the
    real G1 flux is slightly softer, so this somewhat UNDER-estimates removal).
    """
    alpha = ((A - 1.0) / (A + 1.0)) ** 2
    E = _grid(E1, E_TOP)
    w = watt(E)
    p = np.clip((E1 - alpha * E) / np.maximum((1.0 - alpha) * E, 1e-30), 0.0, 1.0)
    return float(_trapz(w * p, E) / _trapz(w, E))


def xi_of_A(A: float) -> float:
    """Mean logarithmic energy decrement  [DERIVED, exact for isotropic CM]."""
    if A <= 1.0 + 1e-9:
        return 1.0
    a = ((A - 1.0) / (A + 1.0)) ** 2
    return 1.0 + a * np.log(a) / (1.0 - a)


def mu_bar_of_A(A: float) -> float:
    return 2.0 / (3.0 * A)


def _u238_sigf_G1() -> float:
    """
    U-238 (n,f) averaged over the Watt spectrum above E1  [DERIVED from an APPROX
    shape of ENDF/B-VIII: 0 below 0.9 MeV, rising to 0.55 b at 2 MeV, flat to
    6 MeV, second-chance plateau ~1.0 b above 6.5 MeV].
    """
    E = _grid(E1, E_TOP) / 1e6
    s = np.interp(E, [0.0, 0.9, 2.0, 6.0, 6.5, 20.0], [0.0, 0.0, 0.55, 0.55, 1.0, 1.0])
    w = watt(E * 1e6)
    return float(_trapz(w * s, E) / _trapz(w, E))


# ---------------------------------------------------------------------------
# Nuclide data
# ---------------------------------------------------------------------------
@dataclass
class Nuclide:
    name: str
    A: float                       # mass number (amu, for kinematics / densities)
    # thermal (2200 m/s) [LITERATURE]
    sig_a0: float                  # absorption
    sig_f0: float = 0.0            # fission
    sig_s_th: float = 0.0          # thermal scattering (free-atom unless noted)
    nu_th: float = 0.0
    # epithermal (G2)
    sig_p: float = 0.0             # potential / epithermal scattering  [LITERATURE]
    RI_a: float = None             # infinite-dilution resonance integral, absorption (None -> 1/v)
    RI_f: float = 0.0              # resonance integral, fission
    sigma_c_shield: float = None   # self-shielding constant (None -> infinitely dilute)
    nu_epi: float = 0.0
    # fast (G1)  [APPROX]
    sig_s1: float = 0.0            # elastic
    sig_in1: float = 0.0           # inelastic (+ (n,2n)) treated as removal
    sig_c1: float = 0.0            # capture
    sig_f1: float = 0.0            # fission
    nu_fast: float = 0.0
    # energy release
    E_capture_gamma_MeV: float = 0.0   # (n,gamma) Q-value, all deposited as gamma
    Z: float = 1.0                     # for electron density (gamma deposition)
    doppler_beta: float = 0.0          # beta_D in I(T) = I(300)[1 + beta_D (sqrt T - sqrt 300)]
    notes: str = ""


def _ri_1v(sig_a0: float) -> float:
    """Resonance integral of a pure 1/v absorber above E2  [DERIVED]:
       I = 2 sigma_0 sqrt(E_0/E2) (1 - sqrt(E2/E1)),  E_0 = 0.0253 eV."""
    return 2.0 * sig_a0 * np.sqrt(0.0253 / E2) * (1.0 - np.sqrt(E2 / E1))


# sigma_c for U-238 chosen so I(300 b) = 3.9*300^0.415 = 41.6 b with I_inf = 275 b [DERIVED]
_SIGC_U238 = 300.0 * ((275.0 / (3.9 * 300.0 ** 0.415)) ** 2 - 1.0)

NUCLIDES: Dict[str, Nuclide] = {
    "U235": Nuclide("U235", 235.044, sig_a0=680.9, sig_f0=582.6, sig_s_th=15.0, nu_th=2.432,
                    sig_p=10.0, RI_a=415.0, RI_f=275.0, sigma_c_shield=1000.0, nu_epi=2.44,
                    sig_s1=4.4, sig_in1=1.4, sig_c1=0.09, sig_f1=1.22, nu_fast=2.60,
                    E_capture_gamma_MeV=6.55, Z=92,
                    notes="thermal/RI [LITERATURE]; sigma_c_shield 1000 b [ASSUMED]; G1 [APPROX]"),
    "U238": Nuclide("U238", 238.051, sig_a0=2.68, sig_f0=0.0, sig_s_th=9.3, nu_th=0.0,
                    sig_p=10.0, RI_a=275.0, RI_f=0.0, sigma_c_shield=_SIGC_U238, nu_epi=0.0,
                    sig_s1=4.5, sig_in1=1.8, sig_c1=0.07, sig_f1=_u238_sigf_G1(), nu_fast=2.75,
                    E_capture_gamma_MeV=4.81, Z=92, doppler_beta=6.1e-3,
                    notes="RI_inf 275 b [LITERATURE]; self-shielding fit to Lamarsh [DERIVED]; "
                          "Doppler beta 6.1e-3 (Hellstrand/Lamarsh oxide A' term, S/M ~ 0 for "
                          "a homogenized dispersion) [ASSUMED]; G1 [APPROX]"),
    "H":    Nuclide("H", 1.008, sig_a0=0.3326, sig_s_th=20.4, sig_p=20.4,
                    sig_s1=2.9, E_capture_gamma_MeV=2.22, Z=1,
                    notes="free-atom scattering; molecular/bound (ZrH, H2 gas) thermal "
                          "scattering kernels neglected [ASSUMED]"),
    "C":    Nuclide("C", 12.011, sig_a0=0.0035, sig_s_th=4.74, sig_p=4.74,
                    sig_s1=2.0, sig_in1=0.05, E_capture_gamma_MeV=4.95, Z=6),
    "O":    Nuclide("O", 15.999, sig_a0=0.00019, sig_s_th=3.76, sig_p=3.76,
                    sig_s1=2.4, sig_in1=0.10, E_capture_gamma_MeV=4.14, Z=8),
    "Be":   Nuclide("Be", 9.012, sig_a0=0.0076, sig_s_th=7.0, sig_p=6.15,
                    sig_s1=2.4, sig_in1=0.15, E_capture_gamma_MeV=6.81, Z=4,
                    notes="(n,2n) multiplication neglected [ASSUMED]"),
    "Zr":   Nuclide("Zr", 91.224, sig_a0=0.185, sig_s_th=6.4, sig_p=6.2, RI_a=0.96,
                    sig_s1=5.0, sig_in1=0.9, sig_c1=0.003, E_capture_gamma_MeV=6.7, Z=40),
    "Nb":   Nuclide("Nb", 92.906, sig_a0=1.15, sig_s_th=6.25, sig_p=6.25, RI_a=8.5,
                    sig_s1=4.5, sig_in1=1.2, sig_c1=0.03, E_capture_gamma_MeV=7.2, Z=41),
    "Mo":   Nuclide("Mo", 95.95, sig_a0=2.48, sig_s_th=5.7, sig_p=5.7, RI_a=24.0,
                    sig_s1=4.6, sig_in1=1.3, sig_c1=0.03, E_capture_gamma_MeV=7.0, Z=42),
    "W":    Nuclide("W", 183.84, sig_a0=18.3, sig_s_th=4.6, sig_p=5.0, RI_a=352.0,
                    sigma_c_shield=_SIGC_U238,
                    sig_s1=4.2, sig_in1=1.6, sig_c1=0.04, E_capture_gamma_MeV=6.2, Z=74,
                    notes="natural W; self-shielding borrows the U-238 law [ASSUMED] -- "
                          "replace with a lattice-code value for any cermet design study"),
}

for _n in NUCLIDES.values():
    if _n.RI_a is None:
        _n.RI_a = _ri_1v(_n.sig_a0)


# ---------------------------------------------------------------------------
@dataclass
class DataUncertainty:
    """Multiplicative perturbations used by the calibration / Sobol studies."""
    RI238: float = 1.0          # U-238 effective resonance integral
    sigf1_238: float = 1.0      # U-238 fast fission
    sigs1: float = 1.0          # all fast elastic scattering
    RI_W: float = 1.0           # tungsten resonance integral (cermet designs)
    C_harden: float = 1.8       # spectral-hardening constant [ASSUMED]
    x_harden_max: float = 0.5   # saturation of Sigma_a/(xi Sigma_s) in the hardening law [ASSUMED]


@dataclass
class GroupXS:
    """Macroscopic 3-group constants for one homogenized composition [1/cm]."""
    D: np.ndarray
    sig_a: np.ndarray
    sig_rem: np.ndarray          # removal g -> g+1 (0 for G3)
    nu_sig_f: np.ndarray
    sig_f: np.ndarray
    chi: np.ndarray
    sig_tr: np.ndarray
    inv_v: np.ndarray            # flux-weighted <1/v> per group [s/cm]
    T_n: float                   # neutron temperature [K]
    # per-nuclide reaction-rate coefficients for energy / kinetics bookkeeping
    nuc_abs: Dict[str, np.ndarray] = field(default_factory=dict)    # N sigma_a per group
    nuc_fis: Dict[str, np.ndarray] = field(default_factory=dict)    # N sigma_f per group
    nuc_nufis: Dict[str, np.ndarray] = field(default_factory=dict)
    xi_sig_s: Dict[str, float] = field(default_factory=dict)        # slowing-down power share


CHI = chi_groups()
E_BIRTH_G1 = mean_birth_energy_G1()          # [eV]
_PREM = {k: elastic_removal_probability(v.A) for k, v in NUCLIDES.items()}


def _inv_v_groups(T_n: float) -> np.ndarray:
    """Flux-weighted <1/v> per group [s/cm]  [DERIVED]."""
    v = lambda E: np.sqrt(2.0 * E * EV_J / M_N_KG) * 100.0     # cm/s
    g1 = 1.0 / v(E_BIRTH_G1)
    g2 = np.sqrt(M_N_KG / 2.0 / EV_J) / 100.0 * 2.0 * (E2 ** -0.5 - E1 ** -0.5) / DU2
    vT = np.sqrt(2.0 * KB_EV * T_n * EV_J / M_N_KG) * 100.0
    g3 = np.sqrt(np.pi) / (2.0 * vT)
    return np.array([g1, g2, g3])


def resonance_integral(nuc: Nuclide, N_nuc: float, sig_bg_total: float, T_fuel: float,
                       unc: DataUncertainty) -> float:
    """Effective (self-shielded, Doppler-broadened) absorption RI [b]."""
    I = nuc.RI_a
    if nuc.sigma_c_shield is not None and N_nuc > 0.0:
        s0 = sig_bg_total / N_nuc                       # background per absorber atom [b]
        I = I * np.sqrt(s0 / (s0 + nuc.sigma_c_shield))
    if nuc.doppler_beta:
        I = I * (1.0 + nuc.doppler_beta * (np.sqrt(max(T_fuel, 1.0)) - np.sqrt(300.0)))
    if nuc.name == "U238":
        I *= unc.RI238
    if nuc.name == "W":
        I *= unc.RI_W
    return float(I)


def macroscopic(comp: Dict[str, float], T_fuel: float, T_mod: float,
                unc: DataUncertainty = None, resonance_comp: Dict[str, float] = None,
                extra_thermal_abs: float = 0.0) -> GroupXS:
    """
    Build 3-group constants from a homogenized composition.
      comp            {nuclide: N [atoms/(b cm)]}
      T_fuel          temperature for Doppler broadening [K]
      T_mod           moderating-medium temperature (xi Sigma_s-weighted) [K]
      resonance_comp  composition seen by the resonance absorbers for self-
                      shielding (defaults to comp: fully homogeneous)
    """
    unc = unc or DataUncertainty()
    rc = resonance_comp if resonance_comp is not None else comp
    sig_bg = sum(N * NUCLIDES[k].sig_p for k, N in rc.items())        # [1/cm]

    S_s1 = sum(N * NUCLIDES[k].sig_s1 * unc.sigs1 for k, N in comp.items())
    # thermal group: neutron temperature from the 1/v absorption at kT_M
    xiSs3 = sum(N * xi_of_A(NUCLIDES[k].A) * NUCLIDES[k].sig_s_th for k, N in comp.items())
    sa_kT = sum(N * NUCLIDES[k].sig_a0 * np.sqrt(T_REF_XS / T_mod) for k, N in comp.items())
    sa_kT += extra_thermal_abs
    # the linear hardening law is only valid for small x = Sigma_a/(xi Sigma_s); heavily
    # loaded HEU graphite cores reach x ~ 3, so x is saturated at x_harden_max [ASSUMED]
    x = sa_kT / max(xiSs3, 1e-12)
    x_s = x / (1.0 + x / unc.x_harden_max)
    T_n = T_mod * (1.0 + unc.C_harden * x_s)
    th = 0.5 * np.sqrt(np.pi) * np.sqrt(T_REF_XS / T_n)       # Maxwellian 1/v factor

    D = np.zeros(3); sa = np.zeros(3); srem = np.zeros(3); nsf = np.zeros(3); sf = np.zeros(3)
    str_ = np.zeros(3)
    nuc_abs, nuc_fis, nuc_nufis, xis = {}, {}, {}, {}
    xiSs2_tot = 0.0
    for k, N in comp.items():
        nd = NUCLIDES[k]
        if N <= 0.0:
            continue
        # ---- G1 ----
        s1 = nd.sig_s1 * unc.sigs1
        f1 = nd.sig_f1 * (unc.sigf1_238 if k == "U238" else 1.0)
        a1 = nd.sig_c1 + f1
        rem1 = s1 * _PREM[k] + nd.sig_in1
        # ---- G2 ----
        I_a = resonance_integral(nd, N, sig_bg, T_fuel, unc)
        a2 = I_a / DU2
        f2 = nd.RI_f / DU2 * (I_a / nd.RI_a if nd.RI_a > 0 else 1.0)   # fission shielded like abs
        xi = xi_of_A(nd.A)
        rem2 = xi * nd.sig_p / DU2
        # ---- G3 ----
        a3 = nd.sig_a0 * th
        f3 = nd.sig_f0 * th
        # transport
        mub = mu_bar_of_A(nd.A)
        tr = np.array([s1 * (1 - mub) + a1 + nd.sig_in1,
                       nd.sig_p * (1 - mub) + a2,
                       nd.sig_s_th * (1 - mub) + a3])
        nu = np.array([nd.nu_fast, nd.nu_epi if nd.nu_epi else nd.nu_th, nd.nu_th])
        sa += N * np.array([a1, a2, a3])
        srem += N * np.array([rem1, rem2, 0.0])
        sf += N * np.array([f1, f2, f3])
        nsf += N * nu * np.array([f1, f2, f3])
        str_ += N * tr
        nuc_abs[k] = N * np.array([a1, a2, a3])
        nuc_fis[k] = N * np.array([f1, f2, f3])
        nuc_nufis[k] = N * nu * np.array([f1, f2, f3])
        xis[k] = N * xi * nd.sig_p
        xiSs2_tot += N * xi * nd.sig_p
    sa[2] += extra_thermal_abs
    D = 1.0 / (3.0 * np.maximum(str_, 1e-12))
    xis = {k: v / max(xiSs2_tot, 1e-30) for k, v in xis.items()}
    return GroupXS(D=D, sig_a=sa, sig_rem=srem, nu_sig_f=nsf, sig_f=sf, chi=CHI.copy(),
                   sig_tr=str_, inv_v=_inv_v_groups(T_n), T_n=float(T_n),
                   nuc_abs=nuc_abs, nuc_fis=nuc_fis, nuc_nufis=nuc_nufis, xi_sig_s=xis)


# ---------------------------------------------------------------------------
# Fission energy release  [LITERATURE: U-235 thermal partition, e.g. Sher/England;
# rounded].  Neutrinos are not recoverable and are excluded.
# ---------------------------------------------------------------------------
E_FISSION_MEV = dict(fragments=169.1, prompt_gamma=7.0, delayed_beta=6.5,
                     delayed_gamma=6.3, prompt_neutron_KE=4.8)

# Gamma energy-absorption coefficient per electron-density-scaled mass
# mu_en/rho ~ 0.0267 cm^2/g for Z/A = 0.5 at ~1.25 MeV  [LITERATURE-APPROX, NIST XCOM]
MU_EN_PER_RHO_ZA05 = 0.0267


def nuclide_mass_g(name: str) -> float:
    return NUCLIDES[name].A / N_A


def electron_density(comp: Dict[str, float]) -> float:
    """Electrons per (b cm) -> scale for Compton deposition."""
    return sum(N * NUCLIDES[k].Z for k, N in comp.items())


def mass_density_g_cc(comp: Dict[str, float]) -> float:
    return sum(N * 1e24 * NUCLIDES[k].A / N_A for k, N in comp.items())


def provenance_table() -> str:
    lines = ["nuclide  sig_a0  sig_f0  RI_a   sig_s1  sig_in1  sig_f1   notes"]
    for k, n in NUCLIDES.items():
        lines.append(f"{k:7s} {n.sig_a0:7.4g} {n.sig_f0:7.4g} {n.RI_a:6.4g} {n.sig_s1:6.3g} "
                     f"{n.sig_in1:7.3g} {n.sig_f1:7.3g}  {n.notes}")
    lines.append(f"chi = {CHI.round(4).tolist()}  [DERIVED, Watt]   "
                 f"E_birth(G1) = {E_BIRTH_G1/1e6:.3f} MeV")
    lines.append("P_remove,elastic(G1): " + ", ".join(f"{k}={v:.3f}" for k, v in _PREM.items()))
    return "\n".join(lines)
