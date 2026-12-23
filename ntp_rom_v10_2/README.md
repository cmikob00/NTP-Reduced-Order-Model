# NTP ROM v10.2

A reduced-order model (ROM) of nuclear thermal propulsion (NTP) built for **Bayesian calibration against Rover/NERVA data and prediction of HALEU designs**. It covers thermofluids, 3-group neutronics, kinetics and stability.

It is designed around three rules:

1. **First principles, few fudge factors.** Heating splits, bypass flow, power shape, radial peaking and kinetics parameters are computed. The only multipliers left are correlation multipliers, and each carries a prior set by the correlation's own scatter.
2. **No leakage.** No model input is ever computed from an observation used in calibration. `selfcheck` tests this directly.
3. **One solve path.** Historic cards, HEU/HALEU design points and calibration draws all call the same `run_spec()`.

## Quick start

```bash
cd ntp_rom_v10_2
pip install numpy scipy matplotlib emcee      # emcee only for calibration

python run_ntp_rom.py selfcheck                       # verification suite (~30 s)
python run_ntp_rom.py historic all                    # every Finseth card, blind (uncalibrated)
python run_ntp_rom.py historic nrx-a6 --kinetics      # + kinetics, period and Bode outputs
python run_ntp_rom.py predict designs/haleu_demo_540MW.json --kinetics
python run_ntp_rom.py compare designs/haleu_demo_540MW.json --kinetics   # same core, HEU vs HALEU
python run_ntp_rom.py historic xe-prime --op all       # every operating point of a card
python run_ntp_rom.py predict designs/fy92_50klbf_mcnp_benchmark.json   # MCNP energy-split benchmark
python run_calibration.py --quick                     # pipeline smoke test (~5 min)
python run_calibration.py                             # full calibration + figures (~40 min, 2 cores)
python run_calibration.py --figures-only              # rebuild the figure set from an existing run
```

## Architecture

```
DesignSpec ──► build_layout (materials.py)        geometry -> volume fractions, compositions
     │
     └──► spec_to_engine_inputs ──► solve_core (coupled.py) ──────────────────────────────┐
                                     │  fixed point:                                       │
                                     │   thermofluid channel (T, p, u, rho_H2)              │
                                     │   + hydraulic bypass (pressure balance)              │
                                     │   ⇄ CoreNeutronics (3-group r/z synthesis)           │
                                     │       -> axial shape, F_r, k_eff, control           │
                                     │       -> energy deposition: fuel / moderator /      │
                                     │          support / upstream                         │
                                     ▼                                                     │
                                run_engine: chamber mixing, nozzle, hot bleed, mass ◄─────┘
                                     └─► kinetics.py (inhour, transients)  stability.py (Bode)
```

| Module | Role | Lineage |
|---|---|---|
| `nuclear_data.py` | 3-group microscopic data with provenance tags; Watt χ; elastic-removal kinematics; self-shielded, Doppler-broadened resonance integrals; neutron temperature | new |
| `materials.py` | fuel systems (graphite composite, ZrC-UO2 cercer, W-UO2 cermet, carbide), moderators, reflectors; homogenization from geometry; heat capacities | new |
| `neutronics.py` | finite-volume multigroup diffusion (slab/cylinder), radial–axial synthesis, drum/shim criticality search, energy deposition, kinetics parameters | generalizes **rxr.py** |
| `kinetics.py` | 12-group isotope-resolved kinetics, inhour roots, step response, ramp transients, self-checks | ported from **period_solver.py** |
| `stability.py` | closed-loop transfer function, Bode diagnostics, D0 verdict; class mode and ROM mode | ported from **ntp_stability.py** |
| `coupled.py` | flow network, deposition-driven heating split, bypass pressure balance, neutronics feedback, chamber mixing | v9 rewritten |
| `fleet_defaults.py` | card gaps (loading, reflector, support, missing diameters), each tagged | new |
| `calibration/` | hierarchical Bayesian calibration (see below) | rewritten |
| `selfcheck.py` | verification suite | new |

## Calibration outputs

`calibration_results/figures/` is the place to start. F01–F10 are interpretable figures in physical units, and `FIGURES.md` holds a caption for each:

| Group | Figures |
|---|---|
| The model | F01 model and workflow overview · F02 a full ROM solution (NRX-A6) |
| What the calibration learned | F03 posterior vs prior · F04 sensitivity of the measurements to each input |
| Where it succeeds | F05 prediction minus measurement per test · F06 power sweeps · F07 leave-one-reactor-out |
| Where it falls short | F08 heat-transfer identifiability · F09 U-238 sensitivity · F10 HALEU uncertainty attribution |

`calibration_results/diagnostics/` holds the statistical diagnostics (parity, LOO z-scores, linearization check, Sobol).

## What changed in v10.2 (see CHANGELOG.md)

- **Radial fuel-loading zoning.** Equal-area loading rings are designed, the way the Rover designers did it, for flat radial power at a hot reference state. The core U mass is held fixed, and the design then stays fixed for every operating state.
  - Zone counts come from Finseth where reported (KIWI-B4D 18, KIWI-B4E 10 with a 12 % ladder, NRX-A6 14, Phoebus-1A 27); other Rover cores use 14.
  - Core F_r drops from ~1.4-1.5 to ~1.02-1.06.
- **Coolant flow bore = hole − 2 × coating** for the historic cards (Finseth reports hole sizes; the NbC went inside them).
- **In-element channel peaking** of 1.095 (NP-TIM-92 explicit unit-cell MCNP) sets the hot channel and orifice sizing, which the homogenized model can't resolve.
- **Blind (uncalibrated) exit-temperature RMS** on the 8 uncensored cards: 251 K (v10.1) → 127 K. Phoebus-2A now uses its leakage-only bypass in historic mode.

## What changed in v10.1

| v10 | v10.1 |
|---|---|
| 12 calibration points; three Table C-1 transcription errors; ">2400 K" used as a value; Phoebus-1B peak/average mixed | **26 operating points on 12 reactors** (Pewee Table D-1 ×7, XE-Prime hold points ×8 with measured inlet state, Phoebus-1B avg + peak, time-consistent NRX/EST); errors fixed; **censored** lower bounds |
| Ideal normal-H2 at the 128 K inlet | **Para-H2 real fluid** below 450 K (Leachman EOS table; no runtime dependency) |
| Uniform-source mean-chord gamma escape; all escaped energy "upstream" (≈5 %) | **Exact cylinder ray geometry**, fission-weighted; reflector absorption vs loss; calorimetric power basis; **2.4 % vs MCNP 2.34 %** on the FY1992 50 klbf design |
| Core Δp from the mean channel while the peak channel got F_r × flow | **Orificed-core hydraulics** (peak channel sets Δp); f_mult 1.23 → 1.05 |
| One observation vector per card, independent across cards | Reactor **blocks**: shared latents, **correlated within-reactor discrepancy**, leave-one-reactor-out |

## What changed from v9 (summary; see CHANGELOG.md)

| v9 | v10 |
|---|---|
| Bypass fraction chosen so the core energy balance **hit the card T_exit** | Bypass flow solved from **pressure balance**; flow-area ratio is a physical latent per card |
| Bypass exit T set from the **card T_chamber** | Bypass heated by the **computed deposition** in non-fuel structure |
| p_in = **1.25 × card P_chamber** | p_in reported, or a fleet nominal that is a **latent** in calibration; optional choked-throat closure |
| `upstream_heating` ~4 % knob | **Computed**: gamma escape, reflector/drum absorption, leaked neutrons, two-pass moderator (≈5 % for Rover, matching the Table C-1 closure of 4 ± 3 %) |
| One-group axial diffusion with placeholder k∞, M², α_T, b_ρ | **3-group** cross sections built from composition; HEU and HALEU differ through physics |
| Radial peaking prescribed | **F_r from the radial solution** |
| f238, β, Λ, α_T entered by hand | **Computed** (fission-neutron split, ⟨1/v⟩, perturbation) |
| Calibration: MAP + Laplace (Nelder–Mead, 80 iterations), card weights 0.35, iid noise | Hierarchical; latents marginalized; measurement σ + discrepancy σ; emcee; Gauss–Newton re-linearization; **nonlinear** posterior predictive; LOO; hold-outs |
| Spearman correlation on posterior draws | **Sobol** indices (Saltelli/Jansen) |

## Calibration design

- **Data:** 12 reactors, 26 operating points, 68 values (2 censored). Points flagged `extras.calibrate` on the cards are used; others stay for reference.
- **Data screens (data only, no ROM involved).**
  - *Energy closure:* ṁ·Δh(T_chamber)/P must fall in [0.85, 1.00 + 2 sd(power, flow)]. With the real-fluid inlet enthalpy every v10.1 point passes.
  - *Duplicated temperatures:* only T_chamber is used. A chamber T computed from the exit T (NRX-A6) is not used.
- **Global parameters:** h_mult, f_mult, K_inlet, μ_γ.
- **Population (hierarchical):** mean and spread of ln(bypass area ratio) for single-pass cores. Phoebus-2A (regenerative) has its own leakage-only prior.
- **Discrepancy:** one σ each for T_exit, T_chamber and P_chamber, with a within-reactor correlation ρ.
- **Latents:** bypass area and power bias per reactor; inlet pressure, inlet temperature and flow per point (measured values enter with their measurement sd). All are integrated out analytically about a linearization of the full ROM, re-linearized three times.
- **Censored values:** a Φ term conditioned on the uncensored values of the block.
- **Checks:** the nonlinear posterior predictive is what's reported (`linearisation_check.png`), plus leave-one-REACTOR-out and the RD-0410 / NF-1 hold-outs.
- **Prior-only inputs:** the U-238 resonance integral, U-238 fast fission, fast scattering and fuel conductivity can't be seen in the historic observables. They pass from prior to the design prediction unchanged.

## Known limitations (state these in the dissertation)

- **Diffusion theory**, 3 groups, homogenized core. Fast-group constants are [APPROX] estimates and should be replaced by a group collapse (NJOY/OpenMC). There are no bound-hydrogen (ZrH) thermal kernels, no Westcott non-1/v factors and no up-scatter, and the spectral-hardening law is saturated [ASSUMED].
- **Synthesis:** r–z coupling is through transverse leakage; the control drums are a uniform thermal absorber in the reflector, plus a flagged in-core shim when the drums can't hold the excess.
- **Unknown inputs:** U loadings for Rover cards are fleet assumptions (0.40 g/cm³, within the tested 0.3–0.65 g/cm³); they affect k_eff and shape, not the energy balance.
- **Energy deposition:** straight-ahead gamma transport with a single μ_en (calibrated scale) in exact finite-cylinder geometry; the fate of end-escapes is [ASSUMED] (inlet end → upstream, exit end → lost); neutron KE by slowing-down share.
- **Radial power:** loading zoning is DESIGNED (flat power at a 1500 K reference state, equal-area rings) rather than read from the as-built loading maps, which are not in the available reports. For NRX-A6 the designed range is 2.7× (inner → outer), against 5.5× reported in g/element (23.9–132.4, a figure that may include the partial periphery elements). In-element peaking (1.095) is taken from NP-TIM-92, not computed.
- **Part-power Pewee points:** inlet p and T are latents with input-scaled priors, and the tie-rod stream heat is the design share of power [ASSUMED].
- **Stability:** lumped parameters come from the steady ROM, so validity is limited to small perturbations. The moderator temperature coefficient for ZrH lacks bound-scattering physics.
- **Calibration:** iterated-Laplace treatment of the per-card latents (not exact ~50-D MCMC); the linearization check quantifies the error.

## Provenance tags

[LITERATURE] tabulated standard value · [APPROX] estimated, to be replaced · [DERIVED] computed from tagged inputs · [ASSUMED] modelling choice. See `nuclear_data.provenance_table()` and `fleet_defaults.py`.

## Version

10.2.0
