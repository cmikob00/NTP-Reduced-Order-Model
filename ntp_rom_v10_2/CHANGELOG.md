# CHANGELOG

## 10.2.1 (2026-12-22)

- **Interpretable figure set built into `run_calibration.py`** (`calibration/figures.py`). There is no separate script; `run_explain.py` and `explain.py` are removed.
- **Ten figures**, in physical units, in `calibration_results/figures/`, grouped as the model (F01 overview, F02 full solution), what the calibration learned (F03, F04), where it succeeds (F05–F07) and where it falls short (F08–F10). `FIGURES.md` holds report-ready captions.
- **New:** F01 (model and calibration workflow) and F02 (NRX-A6 axial and radial solution at posterior-median inputs).
- **Rewording:** titles and captions use standard technical language; each title states the finding.
- **Statistical diagnostics** move to `calibration_results/diagnostics/`.
- **CLI:**
  - `--figures-only` rebuilds the figures from an existing run.
  - `--no-figures` skips them.
  - `--quick` skips the extra prior-only sensitivity runs.
- No physics or calibration changes; the v10.2 calibration results are unchanged.

## 10.2.0 (2026-12-21)

### Radial fuel-loading zoning (new physics)
Every Rover graphite core from KIWI-B4A on varied the uranium loading radially to flatten
the radial power (Finseth 1991; LANL 2021; NP-TIM-92 iterated MCNP "to meet ... a flat
radial power distribution").  v10.1 loaded every core uniformly, so F_r ≈ 1.4-1.5.  That
over-sized the hot channel and the orifice pressure drop, and pushed flow into the bypass.

- **Loading design** (`neutronics.CoreNeutronics._design_zoning`): equal-area rings.
  - The U density in each ring is iterated until the ring-average fission density is flat. The drums sit at their critical position and the core U mass is fixed.
  - The design is done once, at a hot reference state (1500 K, 5 MPa), and is then **fixed hardware** for every operating state. Off-design peaking (part power, other drum angles) is predicted, not re-flattened.
  - Optional discrete loading ladder (`zoning_step_ratio`; KIWI-B4E: 10 loadings ~12 % apart) and peak-loading cap (`zoning_max_multiplier`; FY1992 design: 600 mg/cc).
  - Designs are cached per hardware and nuclear-data set, so calibration re-runs do not redesign.
- **Radial mesh:** zone-aligned, with 3+ cells per ring so the in-ring power gradient sets F_r.
- **Cross sections:**
  - Built at a few loading nodes (geometric grid in U density, self-shielding at each node's actual density) and interpolated per radial cell in ln(m). That is 24 pcm from an exact per-zone evaluation (selfcheck item 8).
  - The axial problem gets the radial-flux-weighted node average. With one node this is bit-identical to v10.1 (checked on NRX-A6, Phoebus-2A, XE-Prime).
  - Energy deposition and the gamma-escape source use the per-cell fission density.
- **Zone counts** (`fleet_defaults.py`):

  | Card | Zones | Source |
  |---|---|---|
  | KIWI-B4D | 18 | reported (12 oxide + 6 beaded) |
  | KIWI-B4E | 10, ladder 1.12 | reported |
  | NRX-A6 | 14 | reported |
  | Phoebus-1A | 27 | reported |
  | other Rover cores | 14 | ASSUMED: median of the reported 5/10/14/18/27 |
  | RD-0410, NF-1 | 0 (uniform) | no zoning reported |

### In-element channel peaking
- `element_channel_peaking` multiplies the core F_r for the hot channel and the orifice sizing (the hottest hole is unorificed). The default of 1.095 is the 9-10 % peak-to-average channel power of the explicit-unit-cell MCNP model in NP-TIM-92 [LITERATURE]. The homogenized diffusion model can't resolve it. RD-0410 uses 1.0.
- Result: hot-channel factor ≈ 1.12-1.16 for zoned Rover cores, vs 1.41-1.54 in v10.1.

### Coolant flow bore net of the coating
- Finseth gives coolant HOLE sizes (0.239 cm KIWI-B4A; 0.254 cm / 0.100 in through Phoebus-1B; 0.279 cm / 0.110 in for Pewee and Phoebus-2A). The NbC coating was deposited inside those holes.
- v10.1 modelled the coating (its own annulus in the layout, neutronics and conduction) but let the gas see the full hole. Cards now set `channel_D_basis="drilled"`, and the flow bore is D − 2 t_coat (`DesignSpec.flow_Dh_m`).
- KIWI-B4E uses its reported 51 µm (0.002 in) coating.
- Why it matters: friction ∝ D^-4.8, so 2.54 → 2.39 mm is +34 % core Δp. Once zoning removed the oversized orifice drop, the calibration otherwise pushed f_mult to 1.6 to recover the measured pressure drops.
- Designs keep `channel_D_basis="flow"` (you specify the bore).

### Fixes
- Phoebus-2A historic-mode bypass area = 0.005, the median of its leakage-only calibration prior. v10.1 used the single-pass 0.05 there and predicted a 24 % cold bypass.

### Blind historic exit temperatures (8 uncensored cards, default inputs)
| | v10 | v10.1 | v10.2 |
|---|---|---|---|
| RMS (K) | 158 | 251 | 127 |
| mean bias (K) | +11 | +160 | +23 |
| Phoebus-2A (K) | +284 | +516 | +9 |

### Design files
- `designs/haleu_demo_540MW.json`, `heu_twin_540MW.json`: 10 rings (DESIGN CHOICE), in-element 1.095 [ASSUMED transferable].
- `designs/fy92_50klbf_mcnp_benchmark.json`: 14 rings, peak loading capped at 600 mg/cc, in-element 1.095 (reported).

### Reporting
- (superseded in 10.2.1) `run_explain.py` / `calibration/explain.py`: eight plain-language figures in physical units.
  - What the results are (E1-E5): what the data taught; ROM minus measurement per test, before and after calibration; power sweeps; leave-one-reactor-out; HALEU uncertainty budget by evidence source.
  - Why they come out that way (E6-E8): the response of the measurements to each knob in noise units; heat transfer moving the fuel but not the measured gas; U-238 sensitivity of a historic core vs HEU and HALEU designs.
- Run printouts show the zoning (rings, loading range, zone power at the operating state) and the hot-channel factor split into core × in-element.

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
