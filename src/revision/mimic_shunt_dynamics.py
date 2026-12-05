"""Phase 3 probe: does delivered flow reduce the (model-inferred) shunt in real
HFNC patients, and how fast? TRAIN split only. Shunt is inverted hourly from
(SpO2, FiO2) through the same gas-exchange model the simulator uses; hours with
SpO2 >= 98 are dropped (saturation is flat there, shunt not identifiable)."""
import json, pathlib, sys
import numpy as np, pandas as pd
from scipy.optimize import brentq
import statsmodels.formula.api as smf
ROOT = pathlib.Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
import patient_model as pm
h = pd.read_csv(ROOT/"revision/mimic/hfnc_hourly.csv.gz")
h = h[(h.split == "train")].dropna(subset=["spo2", "fio2", "flow"])
h = h[(h.spo2 < 98) & (h.spo2 >= 70)].copy()
def inv(s, f):
    g = lambda sh: pm.spo2_inf(f, sh) - s
    try:
        return brentq(g, 0.0, 0.85) if g(0.0) > 0 > g(0.85) else np.nan
    except ValueError:
        return np.nan
h["shunt"] = [inv(s, f) for s, f in zip(h.spo2, h.fio2)]
h = h.dropna(subset=["shunt"]).sort_values(["stay_id", "episode", "hour"])
g = h.groupby(["stay_id", "episode"])
h["shunt_next"] = g.shunt.shift(-1)
h["dt"] = (g.hour.shift(-1).pipe(pd.to_datetime) - pd.to_datetime(h.hour)).dt.total_seconds()/3600
p = h[(h.dt == 1.0)].dropna(subset=["shunt_next"]).copy()
p["d_shunt"] = p.shunt_next - p.shunt
p["wash"] = np.clip((p.flow - 20)/40, 0, 1)
print(f"pairs: {len(p):,} hours, {p.subject_id.nunique():,} patients")
print("shunt quantiles:", p.shunt.quantile([.05,.25,.5,.75,.95]).round(3).to_dict())
# mixed model would be ideal; OLS with patient-clustered SE is sufficient here
m = smf.ols("d_shunt ~ shunt + wash + shunt:wash + fio2", data=p).fit(
    cov_type="cluster", cov_kwds={"groups": p.subject_id})
print(m.summary().tables[1])
# simulator's assumption implies, per hour: d_shunt ≈ -(shunt - 0.6 shunt0)*wash*(1-exp(-60/20)) ≈ -0.38*shunt*wash
lo, hi = p[p.flow <= 35], p[p.flow >= 50]
print(f"mean d_shunt per hour: flow<=35 {lo.d_shunt.mean():+.4f} (n={len(lo)})  flow>=50 {hi.d_shunt.mean():+.4f} (n={len(hi)})")
# matched on current shunt decile
p["dec"] = pd.qcut(p.shunt, 10, labels=False)
tab = p.assign(hiflow=p.flow >= 45).groupby(["dec", "hiflow"]).d_shunt.mean().unstack()
print("d_shunt by shunt decile, low vs high flow:\n", tab.round(4))
out = {"n_pairs": int(len(p)), "n_patients": int(p.subject_id.nunique()),
       "coef": {k: float(v) for k, v in m.params.items()}, "p": {k: float(v) for k, v in m.pvalues.items()},
       "by_decile": {str(k): {str(c): float(v) for c, v in r.items()} for k, r in tab.iterrows()}}
(ROOT/"revision/mimic_shunt_dynamics.json").write_text(json.dumps(out, indent=2))
