# Corrections to the Finseth cards (Finseth 1991 Table C-1, App. D) - APPLIED in v10.1 by tools/update_cards_v10_1.py
| card | issue | Table C-1 / App. D | proposed |
|---|---|---|---|
| kiwi-b4e | T_exit duplicated from T_ch | T_ch 1972 K, fuel exit 2356 K | T_exit = 2356 |
| phoebus-2a | T_exit duplicated from T_ch | T_ch 2256 K, fuel exit 2283 K | T_exit = 2283 |
| nrx-a5 | columns shifted; 2222 K is the "held at 4000 R" threshold from the text | T_ch 2287 K, exit ">2400" | T_ch = 2287; T_exit censored > 2400 |
| nrx-a3 | lower bound used as value | exit ">2400" | T_exit censored > 2400 |
| nrx-est | lower bound used as value; flow inconsistent | exit ">2400"; flow 39.3 kg/s (11-start avg) | T_exit censored; replace OP with time-consistent EP-III Run 1 trace point: ~1146 MW (Linear No.1 = neutron instrument), ~78 lb/s (35.3 kg/s) FE-4 flow, T_ch ~4035 R (2242 K), Pc ~548 psia -> closure 1.01 |
| xe-prime | lower bound lost; core flow vs pump flow; p_in & T_in known | exit ">2400"; core-inlet flow 72.4 lb/s (32.8 kg/s), pump 79.7; dome diluent bleed 5.42 lb/s goes to the TURBINE (never enters the core or chamber); hot bleed 1.91 lb/s taken after the core; core inlet 694 psia / 220 R (122 K); Tc 4100 R | T_exit censored; p_in = 4.785 MPa reported; T_in = 122 K; flow architecture explicit; + 12 more hold points |
| phoebus-1b | peak and average mixed | AVG 1290 MW / Tch 2094 / exit 2306; PEAK 1450 / 2244 / 2456; Pc 5075 kPa is CORE-EXIT pressure | two OPs (avg, peak) -> closures 0.89 / 0.87 (pass screen) |
| nf-1 | inlet T assumed 128 K; periphery bypass ignored | core inlet 622 R (346 K), 695 psia; core dp 228 psi; fuel-cell flow 2.41 lb/s + periphery 1.09 lb/s at exit 660 R | T_in = 346 K, p_in = 4.79 MPa, prescribed periphery stream; core dp observable |
| nrx-a6 | T_ch not independent | Fig D-81: chamber T "calculated from cluster exit gas temperature" | model T_ch as derived (correlated with T_exit) or drop |
| nrx-a5 | p_in unknown | Fig D-77 core inlet ~685 psia (4.72 MPa) | p_in reported (calibration latent had inferred 4.63 MPa) |
| kiwi-b4d, kiwi-b4e | p_in unknown | Figs D-23, D-27 core inlet / plenum pressures | digitize |
| nrx-a6 | throat area | as-measured 59.173 in^2 (Aerojet RN-A-0010 Table 10) | enables throat pressure closure |
