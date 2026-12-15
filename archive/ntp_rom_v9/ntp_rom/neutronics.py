"""
Reduced axial neutronics with thermal / propellant feedback  (new in v3)
=======================================================================
Predicts the axial POWER SHAPE (instead of prescribing a cosine) and the
criticality state of a fueled core, as a 1-D one-group diffusion eigenproblem
with space-dependent multiplication:

    -M^2 phi'' + (1 + M^2 Br^2 + P_ctl) phi = (1/k) kinf(x) phi

    kinf(x) = kinf_ref * g(x)^kappa * [1 + alpha_T (T_f(x) - T_ref)]
                                    * [1 + b_rho (rho_H2(x) - rho_ref)]

  phi        axial flux (normalised later)
  M^2        migration area            Br^2   radial buckling (bare core + reflector savings)
  g(x)       relative axial fuel loading (grading), kappa loading exponent
  alpha_T    fuel-temperature coefficient of kinf  (negative: Doppler/spectrum)
  b_rho      propellant-density coefficient of kinf (positive: added moderation)
  P_ctl      uniform control absorption (Sigma_c/Sigma_a), solved so k_eff = 1
  Robin ends phi(-delta_in)=0, phi(L+delta_out)=0 (extrapolation distances =
             reflector savings; inlet and outlet may differ)

Fission power density  p(x) ~ g(x)^kappa * phi(x)  (fission cross-section follows
the loading; the temperature/density factors act on absorption/moderation).

What this model IS: the physically correct *structure* for how power shape
responds to the thermal-hydraulic state (cold dense hydrogen at the inlet is
reactive, hot fuel is not; reflectors set the end shapes; grading is a design
input).  Its few coefficients are CALIBRATION PARAMETERS.

What it is NOT (yet): a cross-section library.  Defaults are order-of-magnitude
placeholders for a graphite-moderated Rover-type core.  Absolute k_eff, the
control-poison worth, and any HALEU/CERMET prediction require the coefficients
to be fit to higher-fidelity runs (rxr.py, OpenMC, Serpent) or to measured
reactivity data.  Shape *sensitivities* are meaningful; absolute excess
reactivity is not until calibrated.

One-group, radially lumped (average channel); no radial power distribution,
no spectral (thermal/fast) coupling, no delayed-neutron or time dependence.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


@dataclass
class NeutronicsParams:
    k_inf_ref: float = 2.0          # kinf of cold (T_ref), propellant-free, loaded=1 fuel
    M2_m2: float = 0.015            # migration area [m^2]
    T_ref_K: float = 300.0
    alpha_T: float = -3.0e-5        # d ln kinf / dT_fuel  [1/K]
    b_rho: float = 2.0e-3           # d ln kinf / d rho_H2 [1/(kg/m^3)]
    rho_ref: float = 0.0            # propellant density at the kinf_ref state [kg/m^3]
    delta_inlet_m: float = 0.08     # axial extrapolation distance at x=0   [m]
    delta_outlet_m: float = 0.08    # axial extrapolation distance at x=L   [m]
    core_radius_m: float = 0.30     # fueled-core radius (radial buckling)   [m]
    delta_radial_m: float = 0.08    # radial reflector savings               [m]
    loading_exponent: float = 1.0   # kappa: kinf ~ g^kappa (1 = fuel-limited)
    n_cells: int = 80


@dataclass
class NeutronicsResult:
    xc: np.ndarray                  # cell centres [m]
    shape: np.ndarray               # power shape at cell centres, mean = 1
    phi: np.ndarray                 # flux shape (arbitrary norm)
    kinf: np.ndarray                # kinf(x) at the operating state
    k_eff0: float                   # k_eff with NO control poison
    poison: float                   # uniform control absorption for k_eff = 1
    k_eff: float                    # k_eff at the solved poison (should be 1)
    rho_excess: float               # (k_eff0 - 1)/k_eff0, UNCALIBRATED
    peaking: float                  # max / mean of shape
    x_peak: float
    dk_T: np.ndarray                # alpha_T (T - T_ref)  [fractional]
    dk_rho: np.ndarray              # b_rho (rho - rho_ref) [fractional]
    Br2: float
    solved_critical: bool = True


class AxialDiffusionModel:
    def __init__(self, params: NeutronicsParams, L: float,
                 loading: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self.p = params
        self.L = float(L)
        N = params.n_cells
        self.N = N
        self.h = self.L / N
        self.xc = (np.arange(N) + 0.5) * self.h
        xi = self.xc / self.L
        self.g = np.ones(N) if loading is None else np.asarray(loading(xi), float)
        self.gk = self.g ** params.loading_exponent
        self.Br2 = (2.405 / (params.core_radius_m + params.delta_radial_m)) ** 2
        # constant part of A (leakage operator)
        M2, h = params.M2_m2, self.h
        A = np.zeros((N, N))
        idx = np.arange(N)
        A[idx, idx] = 2.0 * M2 / h ** 2
        A[idx[:-1], idx[1:]] = -M2 / h ** 2
        A[idx[1:], idx[:-1]] = -M2 / h ** 2
        # Robin / extrapolated boundaries: replace the missing-neighbour term
        A[0, 0] = M2 / h ** 2 + M2 / (h * (params.delta_inlet_m + 0.5 * h))
        A[-1, -1] = M2 / h ** 2 + M2 / (h * (params.delta_outlet_m + 0.5 * h))
        self.A0 = A
        self.c0 = 1.0 + M2 * self.Br2

    def kinf_x(self, T_f: np.ndarray, rho: np.ndarray):
        p = self.p
        dkT = p.alpha_T * (T_f - p.T_ref_K)
        dkr = p.b_rho * (rho - p.rho_ref)
        kinf = p.k_inf_ref * self.gk * (1.0 + dkT) * (1.0 + dkr)
        return kinf, dkT, dkr

    def _keff(self, kinf, P, vec=False):
        A = self.A0 + np.eye(self.N) * (self.c0 + P)
        w, v = eigh(np.diag(kinf), A, subset_by_index=[self.N - 1, self.N - 1])
        if vec:
            phi = v[:, 0]
            if phi.sum() < 0:
                phi = -phi
            return float(w[0]), np.abs(phi)
        return float(w[0])

    def solve(self, T_f: np.ndarray, rho: np.ndarray) -> NeutronicsResult:
        kinf, dkT, dkr = self.kinf_x(T_f, rho)
        k0 = self._keff(kinf, 0.0)
        lo = -0.95 * self.c0
        hi = 2.0 * float(np.max(kinf))
        solved = True
        try:
            P = brentq(lambda P: self._keff(kinf, P) - 1.0, lo, hi, xtol=1e-10, rtol=1e-12)
        except ValueError:
            P, solved = 0.0, False
        k, phi = self._keff(kinf, P, vec=True)
        p = self.gk * phi
        p = p / np.mean(p)
        ipk = int(np.argmax(p))
        return NeutronicsResult(
            xc=self.xc, shape=p, phi=phi, kinf=kinf, k_eff0=k0, poison=float(P),
            k_eff=k, rho_excess=(k0 - 1.0) / k0, peaking=float(p[ipk]),
            x_peak=float(self.xc[ipk]), dk_T=dkT, dk_rho=dkr, Br2=self.Br2,
            solved_critical=solved)
