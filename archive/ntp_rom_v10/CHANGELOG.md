# CHANGELOG

## 10.1.0 (2026-12-21)

Driven by a review of Finseth (1991) Appendices C/D, the FY1992 NERVA-derivative
MCNP study (NP-TIM-92), the CY1967 NERVA summary and the other NTRS documents.
Transcriptions are in `docs/data_transcriptions/`.

### Data (cards; `tools/update_cards_v10_1.py`, every edit noted on the card)
- **Transcription errors fixed against Table C-1:** KIWI-B4E T_exit 1972 → 2356 K; Phoebus-2A T_exit 2256 → 2283 K (both had copied the chamber column); NRX-A5 T_ch 2222 → 2287 K (2222 K was the "4000 R" hold threshold in the text).
- **Censored values:** the Table C-1 entries ">2400 K" (NRX-A3, NRX-A5, NRX/EST, XE-Prime fuel exit) are lower bounds now, not values.
- **Phoebus-1B** is split into its Table C-1 average (1290 MW) and peak (1450 MW) points; v10 mixed peak power with average temperatures. 5075 kPa is the core-exit pressure.
- **NRX/EST:** a time-consistent EP-III Run 1 point (1146 MW, 35.3 kg/s, 2242 K, 548 psia) replaces the Table C-1 averages, whose energy closure was 1.16.
- **XE-Prime:** 8 steady hold points, 204–1137 MW, with MEASURED core-inlet flow, pressure and temperature (App. D, from RN-S-0510). Core flow is pump flow minus the dome diluent bleed, which goes to the turbine.
- **Pewee-1:** 7 Table D-1 points, 125–503 MW (LA-4217-MS). Inlet p and T are not measured there, so they are latents. Their priors are scaled from the Fig. 37 design point by P/ṁ (inputs only).
- **NF-1 (hold-out):** core inlet 346 K / 4.79 MPa, a 1.09 lb/s periphery stream and the core-outlet pressure (Table D-2). v10 assumed a 128 K inlet with no periphery flow.
- **NRX-A5:** core-inlet pressure 685 psia digitized from Fig. D-77. **NRX-A6:** the chamber T was computed from the cluster exit T (Fig. D-81), so it is no longer a second observation.
- **Phoebus-2A:** its reported regenerative two-pass tie-tube cooling is modelled (support heat upstream; only periphery leakage reaches the chamber).
- The calibration set grows from 12 points / ~31 values to **26 operating points / 68 values on 12 reactors**.

### Physics
- **Para-hydrogen real fluid below 450 K** (`gasprops.py`): a Leachman-EOS departure table (`data/parah2_departure.npz`, from `tools/make_parah2_table.py`; CoolProp is NOT needed at run time) adds dh, ds, Z, cp and a. It tapers to the ideal model between 350 and 450 K, where para and normal H2 coincide. v10 was 0.37 MJ/kg low between 128 and 300 K (~1.3 % of the core enthalpy rise). The channel continuity equation uses general (∂lnρ/∂T)_p and (∂lnρ/∂p)_T. `NTP_ROM_IDEAL_H2=1` restores v10.
- **Gamma escape and where it goes** (`neutronics._escape_kernel`): exact finite-cylinder ray geometry, weighted by the computed fission-source distribution, replaces the uniform-source mean-chord formula. Escaped energy is followed into the reflector (absorbed → upstream, transmitted → lost) or out of the ends (inlet → upstream, exit → lost). New `EnergySplit.lost`.
  - **Benchmark:** the FY1992 50 klbf design gets 2.4 % out-of-core heating vs the MCNP 2.34 %. v10 gave ~5 %, which is why μγ dominated the v10 Sobol indices.
- **Power basis:** Rover/NERVA powers are enthalpy balances (`power_basis="calorimetric"`). Energy that leaves the engine is not in them, so in-engine fractions are renormalized. Design powers stay thermal ratings (`"thermal"`).
- **Orificed core hydraulics:** Rover/NERVA channels had orifice-jets sized for a uniform exit temperature (Finseth p. 33).
  - v10 already gave the peak channel F_r × the mean flow thermally, but took the core Δp from the mean channel.
  - Now the unorificed peak channel sets the plenum-to-plenum Δp, and the mean channel's orifice makes up the difference (`orificing="uniform_exit_T"`; `"none"` gives an unorificed core).
  - This removed the friction-factor inflation: f_mult posterior 1.23 → 1.05.

### Calibration
- **The likelihood unit is a reactor:** its operating points are a block.
  - Bypass area and power bias are shared latents. Inlet p, inlet T and flow are per point.
  - Discrepancies of the same observable correlate within a reactor (ρ sampled, `z_rho_disc`), so Pewee's 7 points and XE-Prime's 8 do not count as independent reactors.
- **Censored likelihood:** Φ terms for the lower bounds, conditioned on the uncensored values.
- **New latent `ln_T_in`:** measured inlet T has measurement sd; otherwise sd 0.10. Measured inlet pressures enter with their measurement sd.
- **Energy-closure screen:** the upper limit is 1.00 + 2 sd of the point's power/flow errors. A hard 1.00 rejected neutron-instrument points once the real-fluid inlet enthalpy is used.
- **Leave-one-out** leaves out a whole reactor. PPC, latents and linearizations are keyed `card@op`.

### Verification
- selfcheck item 7: para-H2 enthalpy and density vs the Leachman EOS; FY1992 MCNP out-of-core heating; the no-leak guard now also covers Pewee-1 and XE-Prime.
- New design file `designs/fy92_50klbf_mcnp_benchmark.json`.

## 10.0.0 (2026-12-20)

### Removed: data leakage (v5–v9)
- `driver._infer_default_bypass` is deleted. It chose the bypass fraction so the core stream hit the card's T_exit, and set the bypass exit temperature from the card's T_chamber. It applied to 11 of 12 calibration cards.
- `design_spec_from_card` no longer sets p_in = 1.25 × observed chamber pressure (9 of 12 cards). p_in is now the reported value or a fleet nominal, tagged `p_in_source`, and is a latent parameter in calibration.
- `selfcheck` test 6 perturbs every observable on a card by 37 % and asserts that no model input changes.

### Removed: fudge factors
- `upstream_heating_fraction` is computed from energy deposition (it can still be overridden).
- `bypass_scale` is gone. The bypass is a hydraulic path (`BypassPath`): Darcy friction plus minor losses, with flow from the pressure balance against the fuel channels.
- The one-group placeholders `k_inf_ref`, `M2_m2`, `alpha_T`, `b_rho` and `loading_exponent` are gone.
- `radial_peaking` defaults to the neutronics F_r.

### New physics
- `nuclear_data.py`: 3 groups (0.821 MeV / 0.625 eV); Watt-spectrum χ; exact elastic-removal kinematics; narrow-resonance self-shielding fitted to Lamarsh's homogeneous U-238 correlation; Hellstrand-type Doppler; hardened neutron temperature.
- `materials.py`: compositions and volume fractions from geometry; fuel systems `graphite_composite`, `cercer_ZrC_UO2`, `cermet_W_UO2`, `carbide_ZrNbC`; ZrH, graphite, Be, H2O.
- `neutronics.py` (generalizes rxr.py): multigroup finite-volume diffusion; radial/axial transverse-leakage synthesis; drum criticality search with an in-core shim fallback; energy deposition; f238, Λ and reactivity coefficients.
- `kinetics.py` (from period_solver.py): ROM-derived Core; inhour, step response, transients, self-checks.
- `stability.py` (from ntp_stability.py): class mode (PDF check) and ROM mode with lumped parameters derived from the steady solution.
- Moderator cooling: `two_pass` (heat upstream) or `parallel` (bypass). Optional pump-exit inlet temperature and choked-throat pressure closure.
- `compare` mode: HEU vs HALEU twins of the same core.

### Calibration (rewritten)
- Hierarchical: global, population, discrepancy and per-card latents; data-only screens; analytic marginalization of latents about a Gauss–Newton linearization of the full ROM; emcee; nonlinear posterior predictive; importance-sampling LOO; hold-out and screened-card predictions; design propagation for HALEU and the HEU twin; Sobol indices.

### Other
- Calibration uses the measured operating point (Table C-1 or achieved average) rather than design state points.
- The output folder structure is unchanged; new files: `CHANGELOG.md`, `designs/heu_twin_540MW.json` and the new modules above.
