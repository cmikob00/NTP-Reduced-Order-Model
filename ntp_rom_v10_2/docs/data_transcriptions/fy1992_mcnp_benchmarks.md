# NASA FY1992 "Rover/NERVA-derived NTP" (Rockwell/Westinghouse, NP-TIM-92) - MCNP design benchmarks (pp. 86-100)
Design bases: NERVA prismatic FE 52" long, 0.753" hex, 19 channels; peak loading 600 mg U/cc; ZrH tie tubes (SNRE/Pewee max ZrH);
  1.18 MW/element; 2550 K chamber; 784 psia chamber; critical drum angle 80 deg; target k-excess 0.05 & flat radial power (MCNP 3B, ENDF/B-V, coupled n-gamma).
Sizes:            25K     50K     75K
 Fuel:support     3:1     6:1     6:1
 Power MW         512     1024    1536
 Flow lb/s        28.2    56.3    84.5
 Core dia in      18.8    25.2    30.7 (30.66 eff.)
 ZrH (rel SNRE)   1.0     1.0     0.4
 Reflector in     8.0     5.1     4.8 (4.785)
 Drums                    12      18
 PV OD in         38.8    41.9    47.7
Reactivity coefficients (50K): drum worth 7.3 cents/deg at 80 deg; core volume 38.9 c/%; fuel loading 15.6 c/%; ZrH loading 19.2 c/%;
  reflector thickness 18.7 c/%; drum span $5.83 (12 drums) vs $7.34 (18 drums).
Component heating (50K, MCNP cell tallies): core fuel+supports 1000 MW (97.66%); core periphery filler+seals 6.6 (0.65%);
  core barrel 2.4 (0.24%); reflector+drums 11.4 (1.12%); support plate 1.4 (0.13%); BATH shield 0.7 (0.07%); balance 1.4 (0.13%); total 1024.
  => non-core ("upstream") deposition 2.34% vs ROM v10 computed ~5.2%  (ROM gamma-escape model ~2x too high)
Heterogeneity: explicit unit cell gives local channel peak/avg 9-10%; smeared model similar.
Tie tube: ~0.18 MW transferred to tie tube (per tie tube, full power, check context p.~1370 of text); "~70% of flow cools tie tubes and moderator" (SNRE-type two-pass).
