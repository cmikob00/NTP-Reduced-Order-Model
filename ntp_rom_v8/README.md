# ntp_rom v5 - reduced-order NTP model calibrated-ready against Finseth (1991)

    python run_ntp_rom.py pewee --op all          # both Pewee-1 operating points
    python run_ntp_rom.py nrx --stream tie:3.9:28:260 --close-pressure K_inlet
    python -m ntp_rom.historic                    # Table C-1: Isp convention + energy closure
    python -m unittest discover -s tests -v       # regression tests (16)
    python scripts/build_cards.py                 # regenerate cards/*.json from Finseth

Layout
    ntp_rom/gasprops.py     equilibrium H2/H thermodynamics (NASA polynomials), isentropes
    ntp_rom/thermofluid.py  1-D channel solver (total-enthalpy energy eq., Mach, wall T, inlet orifice)
    ntp_rom/neutronics.py   axial diffusion + feedback -> predicted power shape (coefficients UNCALIBRATED)
    ntp_rom/coupled.py      streams, plenum mixing, hot channel, shape iteration
    ntp_rom/fuel.py         radial fuel conduction (Kirchhoff, k(T))
    ntp_rom/nozzle.py       real-gas isentropic nozzle (equilibrium / frozen)
    ntp_rom/turbopump.py    hot-bleed cycle      ntp_rom/mass.py   parametric mass (crude)
    ntp_rom/diagnostics.py  conservation checks + card energy closure
    ntp_rom/historic.py     Finseth Table C-1 (19 tests)
    ntp_rom/test_cards.py   card schema; cards/*.json carry per-number provenance
    ntp_rom/driver.py       orchestration + CLI      ntp_rom/reporting.py  console/CSV/plots

Card definitions (Finseth): T_exit_gas_K = FUEL-EXIT gas T (core stream); T_exit_peak_K = peak fuel-exit
gas T (not solid fuel); T_chamber_K = mixed chamber T; Isp_s = 17.17*sqrt(T_fuel_exit), a temperature
metric, not delivered Isp.  Source tags: reported / derived / digitized / assumed.
