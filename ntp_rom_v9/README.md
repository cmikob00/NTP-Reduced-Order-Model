# NTP ROM v9

Reduced-order Nuclear Thermal Propulsion thermofluid model with a **shared solve path** for:

- **Historic mode** — Finseth Rover/NERVA test cards → predict → residual vs observations  
- **Prediction mode** — arbitrary DesignSpec (HEU or HALEU) → predict FoMs only  

## Quick start

```bash
cd ntp_rom_v9
python run_ntp_rom.py historic                 # all Finseth cards
python run_ntp_rom.py historic pewee-1
python run_ntp_rom.py historic all --out-dir results_all
python run_ntp_rom.py predict --demo-haleu
python run_ntp_rom.py predict designs/haleu_demo_540MW.json
```

## Architecture

```
DesignSpec  →  spec_to_engine_inputs  →  run_engine  →  EngineResult
                     (same code)
                        │
             ┌──────────┴──────────┐
        historic                 prediction
        (card residuals)         (FoMs only)
```

- `ntp_rom/design_spec.py` — DesignSpec, `design_spec_from_card`, `example_haleu_spec`
- `ntp_rom/driver.py` — CLI + shared path
- `ntp_rom/test_cards.py` + `cards/*.json` — Finseth observations
- Physics: thermofluid, coupled, gasprops, nozzle, turbopump, neutronics, fuel, mass

## Historic verification (smoke)

| Card | ΔT_exit | ΔIsp Finseth | Notes |
|------|---------|--------------|-------|
| Pewee-1 | ~−1 K | ~+3 s | Excellent |
| NRX-A6 | ~−39 K | ~−22 s | Residual level pre-calibration |

Chamber pressure remains systematically high (~+0.4–0.8 MPa) pending hydraulic calibration (`--close-pressure`).

## Prediction-mode DesignSpec fields

Required: power, mdot, geometry, fuel_system.  
For HALEU: enrichment_wt_pct, f238, beta_total, Lambda_s, alpha_T_per_K (see ANL/NSE-20/55 and period_solver notes).

Auto-bypass inference is **off** in prediction mode (`allow_auto_bypass=False`).

## Version

9.0.0 — DesignSpec dual-mode architecture; Finseth historic path preserved.
