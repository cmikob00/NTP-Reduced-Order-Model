# NTP Reduced-Order Model Development Log
## Path to Bayesian Calibration Readiness

**Context.** This note records the modeling and validation steps taken to bring a reduced-order Nuclear Thermal Propulsion (NTP) thermofluid model to a state suitable for Bayesian calibration against Rover/NERVA historical data, with eventual application to a HALEU-based design prediction. It is written as a working dissertation record, not a polished journal paper.

**Primary data source.**  
Finseth, J. L., *Rover Nuclear Rocket Engine Program: Overview of Rover Engine Tests*, NASA-CR-184270 / N-92-15117, Sverdrup Technology / NASA, February 1991. Table C-1 and the accompanying test narratives supply the macro performance data (power, full-power duration, chamber and fuel-exit temperatures, chamber pressure, mass flow, and “ideal vacuum” specific impulse) used throughout.

---

### 1. Test-card registry and driver

Historical reactor and engine tests were encoded as structured JSON “test cards” (schema v5) with explicit uncertainty provenance (`reported` / `derived` / `assumed`). Cards covered the principal Rover/NERVA points used in this work, including Pewee-1, NRX-A2 through A6, NRX/EST, Phoebus-1A/1B/2A, XE-Prime, KIWI-B4D/B4E, NF-1, and the Soviet RD-0410 as an out-of-family check.

A thin CLI (`run_ntp_rom.py`) and driver load cards by alias, run single or batch cases (`all`), and write per-run diagnostics plus a master `all_results.csv`. Approximate core volumes were assigned only for the parametric mass model; they do not affect the thermofluid solution.

**Design choice.** Cards keep Finseth’s tabulated values as the observational truth for calibration. Geometry and stream data that Finseth did not report are flagged rather than invented silently.

---

### 2. Reduced-order model structure (brief)

The ROM solves a 1-D channel energy/momentum problem with:

- Total enthalpy rise from reactor power (after an upstream-heating fraction consistent with Table C-1 energy closure).
- Optional parallel streams (tie-rod / periphery style).
- Chamber mixing of core and cool streams.
- A simple nozzle + optional hot-bleed cycle for delivered thrust and Isp.
- Finseth’s ideal-vacuum Isp retained only as a **diagnostic**, not as the engine performance metric.

Governing assumptions are those of a fast engineering model: equilibrium or frozen H₂ properties, prescribed or diffusion-based axial power shape, and no full CFD or multi-group neutronics in the residual path.

---

### 3. Batch execution and early residual behavior

All cards were run. Residuals against Finseth were large at first, especially in fuel-exit temperature and the Finseth Isp metric. NF-1 was set aside for calibration (water-moderated fuels test bed, not a propulsion reactor). Early NRX/KIWI points were retained but marked lower confidence. NRX-A2 was added from Finseth Table C-1 for completeness of the early NERVA series.

Batch outputs were extended to a single CSV of all runs and a thrust–Isp overview plot. That plot remains useful for communication; it is **not** the primary fidelity figure for calibration.

---

### 4. Interpretation of Finseth “ideal vacuum Isp”

Finseth states explicitly (NASA-CR-184270):

> Ideal vacuum specific impulse is reported throughout this document. The calculated value assumes an infinite nozzle expansion ratio, without losses, discharging into a perfect vacuum. Furthermore, the specific impulse value is based on the temperature of the hydrogen gas exiting the fuel elements — NOT the nozzle chamber temperature. No dissociation/recombination is assumed. With these assumptions, the calculation for ideal vacuum specific impulse, Isp, using hydrogen gas becomes:
>
> \( I_{sp} = 12.8 \sqrt{T_e} \)
>
> where \( T_e \) is the average fuel element exit gas temperature in degrees Rankine.

Converting Rankine to kelvin (\(\sqrt{1.8} \approx 1.3416\)):

\[
12.8 \times 1.3416 \approx 17.17 \quad\Rightarrow\quad I_{sp} \approx 17.17\sqrt{T_K}.
\]

Thus Finseth Isp is a **proxy for fuel-exit temperature**, not a measured delivered engine Isp. Residualing the ROM’s delivered Isp against Finseth Isp mixes two different quantities and produces a spurious systematic “bias.”

**Decision.** The ROM reports both:

- `Isp_delivered` — \( F/(\dot{m}\, g_0) \) from mixed chamber, nozzle, and bleed (first-principles performance metric).
- `Isp_finseth_equiv` — \( 17.17\sqrt{T_{\text{fuel exit}}} \) (card-comparison metric only).

Likelihood terms for calibration use temperatures and pressures, not Finseth Isp as an independent observable.

---

### 5. Systematic under-prediction of \( T_{\text{exit}} \) and the bypass correction

Most cards list **total** mass flow but do **not** tabulate parallel cool streams, even when \( T_{\text{exit}} > T_{\text{chamber}} \). Assigning 100% of \(\dot{m}\) to the fuel channels under-predicts fuel-exit temperature (and therefore Finseth Isp).

**Minimal correction (0-D energy split only):** when a card has no streams, infer a cool bypass fraction from the fuel-exit energy balance

\[
(1-f)\,\dot{m}\,[h(T_{\text{exit}})-h(T_{\text{in}})] \approx P(1-f_{\text{upstream}}),
\]

clipped to a physical band, and inject a single lightly heated parallel stream. Cards that already carry stream data (e.g. Pewee) are left unchanged. The user can override or disable this with `--bypass-fraction`.

This is not new transport physics; it restores consistency between tabulated total flow and tabulated fuel-exit temperature.

---

### 6. Primary fidelity figure: observables parity

A batch parity plot was added for the quantities the cards actually constrain:

| Observable | Role |
|------------|------|
| Fuel-exit gas temperature \( T_{\text{exit}} \) | Primary thermo constraint (Finseth Isp carries the same information) |
| Chamber / mixed temperature | Mixing and energy closure |
| Chamber pressure | Hydraulic constraint |
| Power and \(\dot{m}\) | Inputs / balance checks (expected to lie on 1:1) |

**Observed status after the bypass work (all-card batch):**

- Power and \(\dot{m}\): on 1:1 (inputs).
- \( T_{\text{exit}} \): mean residual \(\sim -20\,\mathrm{K}\), RMS \(\sim 90\,\mathrm{K}\).
- Chamber \( T \): mean near zero, RMS larger (\(\sim 140\,\mathrm{K}\)) — limited stream data.
- Chamber pressure: systematic high bias \(\sim +0.5\,\mathrm{MPa}\) — friction / inlet loss not yet calibrated.

These residuals are consistent with Finseth table quality and with a reduced-order model that does not invent missing stream breakdowns. They are in a regime where statistical calibration is appropriate.

---

### 7. Calibration set philosophy

**Primary (higher weight):** Pewee-1, NRX-A6, NRX-A5, NRX/EST, Phoebus-1A/1B/2A, XE-Prime, KIWI-B4E.

**Lower confidence (down-weight or hierarchical discrepancy):** NRX-A3, NRX-A2, KIWI-B4D.

**Exclude from primary fit:** NF-1 (different regime).

**Out-of-family check:** RD-0410 (Soviet ZrH-moderated design).

Likelihood should target \( T_{\text{exit}} \), \( T_{\text{chamber}} \), and \( p_c \). Global parameters of interest include upstream heating, bypass/stream fraction, heat-transfer multiplier, and hydraulic factors (\( f_{\text{mult}} \), \( K_{\text{inlet}} \), or roughness). A discrepancy term on chamber temperature (and optionally \( T_{\text{exit}} \)) accounts for missing stream detail without overfitting.

**Posterior predictive quantities for HALEU work:** delivered Isp, thrust, and peak fuel temperature, with uncertainty that includes both parameter posterior and discrepancy — not the raw historical \( T_{\text{exit}} \) RMS alone.

---

### 8. Readiness judgment

The ROM is **ready to enter Bayesian calibration**. Remaining biases (especially chamber pressure and chamber-temperature scatter) are of the kind calibration is meant to resolve. Further hand-tuning of correlations is not required before defining the prior, likelihood, and predictive targets.

What calibration will *not* do is turn Finseth’s tables into precision delivered-Isp data. Delivered performance for a HALEU engine will rest on the calibrated core thermofluids plus the nozzle/bleed bookkeeping, with uncertainty that should be reported honestly and, where possible, checked against the few true engine-system tests (NRX/EST, XE-Prime).

**Note on predictive uncertainty.** The historical \( T_{\text{exit}} \) residual RMS is a lower bound on predictive uncertainty for a new design until hydraulics and mixing discrepancy are included in the posterior. After calibration, credible intervals on HALEU \( T_{\text{exit}} \) or delivered Isp should generally be somewhat wider than that RMS alone; that widening is correct, not a defect.

---

### 9. Literature (working set)

1. Finseth, J. L. (1991). *Rover Nuclear Rocket Engine Program: Overview of Rover Engine Tests*. NASA-CR-184270 (also N-92-15117). Sverdrup Technology, Inc., Huntsville, AL / NASA.

2. Finseth (1991), section on “Specific Impulse Calculations”: definition of ideal vacuum Isp as \( 12.8\sqrt{T_e} \) (Rankine), based on fuel-element exit gas temperature, infinite expansion, no losses, no dissociation.

3. Rover/NERVA program context for engine-system tests (NRX/EST, XE-Prime) as summarized in Finseth (1991) and standard NERVA retrospectives.

4. *(To be expanded in the dissertation)* Emrich, W. J., *Principles of Nuclear Rocket Propulsion* (or equivalent NTP text) for thermofluid and cycle context; standard references on hierarchical Bayesian calibration and model discrepancy (e.g. Kennedy & O’Hagan–style formulations) for the UQ methodology chapter.

---

### 10. One-line status for the dissertation notebook

*A Finseth-based test-card ROM was brought to calibration readiness by correcting mass-flow/stream consistency, separating Finseth’s temperature-proxy Isp from delivered Isp, and quantifying residuals on the observables the cards actually constrain; Bayesian calibration is the next step, not further reduced-order patches.*

---

*Document generated as a working record of model development preceding Bayesian calibration of the NTP reduced-order model.*
