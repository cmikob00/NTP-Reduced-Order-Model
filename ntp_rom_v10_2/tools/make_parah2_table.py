"""
Generate ntp_rom/data/parah2_departure.npz  (run once; needs CoolProp >= 6).
The ROM itself does NOT need CoolProp: it reads the shipped .npz.

Stored on a uniform (T, ln p) grid, for para-hydrogen (Leachman et al. 2009 EOS via
CoolProp 'ParaHydrogen'):
  dh  = [h_para(T,p) - h_para(T_REF,P_REF)] - [h_ig(T) - h_ig(T_REF)]   J/kg
  ds  = [s_para(T,p) - s_para(T_REF,P_REF)] - [s_ig(T,p) - s_ig(T_REF,P_REF)]  J/kg/K
  Z, cp_real, a_real
where h_ig / s_ig are the ROM's own ideal-gas (NASA) normal-H2 functions, so
ROM h = h_ig + dh is the para-hydrogen real-fluid enthalpy expressed on the ROM's
absolute enthalpy scale (anchored at 600 K, 0.1 MPa where para = normal = ideal).
"""
import sys, numpy as np
from pathlib import Path
import CoolProp.CoolProp as CP
here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))
from ntp_rom import gasprops as gp

T_REF, P_REF = 600.0, 1.0e5
T = np.arange(20.0, 462.0, 2.0)
lnp = np.linspace(np.log(0.2e6), np.log(15.0e6), 61)
F = "ParaHydrogen"
h0 = CP.PropsSI("H", "T", T_REF, "P", P_REF, F)
s0 = CP.PropsSI("S", "T", T_REF, "P", P_REF, F)
g0 = gp._ideal(T_REF, P_REF)
shape = (T.size, lnp.size)
dh, ds, Z, cp, a = (np.zeros(shape) for _ in range(5))
for i, t in enumerate(T):
    for j, lp in enumerate(lnp):
        p = float(np.exp(lp))
        try:
            h = CP.PropsSI("H", "T", t, "P", p, F); s = CP.PropsSI("S", "T", t, "P", p, F)
            Z[i, j] = CP.PropsSI("Z", "T", t, "P", p, F)
            cp[i, j] = CP.PropsSI("C", "T", t, "P", p, F)
            a[i, j] = CP.PropsSI("A", "T", t, "P", p, F)
        except ValueError:          # exactly on the saturation line: nudge
            t2 = t + 1e-3
            h = CP.PropsSI("H", "T", t2, "P", p, F); s = CP.PropsSI("S", "T", t2, "P", p, F)
            Z[i, j] = CP.PropsSI("Z", "T", t2, "P", p, F)
            cp[i, j] = CP.PropsSI("C", "T", t2, "P", p, F)
            a[i, j] = CP.PropsSI("A", "T", t2, "P", p, F)
        gi = gp._ideal(t, p)
        dh[i, j] = (h - h0) - (gi.h - g0.h)
        ds[i, j] = (s - s0) - (gi.s - g0.s)
out = here / "ntp_rom" / "data" / "parah2_departure.npz"
out.parent.mkdir(exist_ok=True)
np.savez_compressed(out, T=T, lnp=lnp, dh=dh, ds=ds, Z=Z, cp=cp, a=a,
                    meta=np.array(f"CoolProp {CP.get_global_param_string('version')} ParaHydrogen; "
                                  f"T_REF={T_REF} P_REF={P_REF}"))
print("wrote", out, shape)
