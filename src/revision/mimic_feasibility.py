"""Feasibility count for path B on full MIMIC-IV 3.1 (read-only, prints counts only)."""
import pandas as pd, numpy as np
import os
SRC = os.path.join(os.environ.get("MIMIC_DIR", "mimiciv/3.1"), "hfnc_chartevents.csv.gz")
ITEMS = {226732: "device", 220277: "spo2", 220210: "rr", 223835: "fio2", 223834: "flow"}
d = pd.read_csv(SRC, usecols=["stay_id", "charttime", "itemid", "value", "valuenum"])
d = d[d.itemid.isin(ITEMS)]
d["charttime"] = pd.to_datetime(d.charttime)
dev = d[d.itemid == 226732][["stay_id", "charttime", "value"]].rename(columns={"value": "device"})
num = d[d.itemid != 226732].pivot_table(index=["stay_id", "charttime"], columns="itemid",
                                         values="valuenum", aggfunc="mean").reset_index()
num.columns = ["stay_id", "charttime"] + [ITEMS[c] for c in num.columns[2:]]
num = num.sort_values(["stay_id", "charttime"])
dev = dev.sort_values(["charttime"])
m = pd.merge_asof(num.sort_values("charttime"), dev, on="charttime", by="stay_id",
                  direction="backward", tolerance=pd.Timedelta("4h"))
m = m.sort_values(["stay_id", "charttime"])
h = m[m.device == "High flow nasal cannula"].copy()
print("HFNC stays:", h.stay_id.nunique(), " charted HFNC timepoints:", len(h))
for c in ("spo2", "rr", "fio2", "flow"):
    print(f"  {c}: non-null {h[c].notna().sum():,}  median {h[c].median():.1f}  "
          f"p5-p95 {h[c].quantile(.05):.1f}-{h[c].quantile(.95):.1f}")
# sampling interval of SpO2 during HFNC
s = h.dropna(subset=["spo2"])
gap = s.groupby("stay_id").charttime.diff().dt.total_seconds().div(60).dropna()
print(f"SpO2 charting interval (min): median {gap.median():.0f}, p25 {gap.quantile(.25):.0f}, p75 {gap.quantile(.75):.0f}")
# titration events: FiO2 change between consecutive FiO2 charts within a stay
f = h.dropna(subset=["fio2"])[["stay_id", "charttime", "fio2", "flow"]].copy()
f["fio2"] = np.where(f.fio2 <= 1.0, f.fio2 * 100, f.fio2)
f["dF"] = f.groupby("stay_id").fio2.diff()
f["dt"] = f.groupby("stay_id").charttime.diff().dt.total_seconds() / 60
ev = f[(f.dF.abs() >= 5) & (f.dt <= 240)]
print(f"FiO2 changes >=5 points (<=4h apart): {len(ev):,}  up {int((ev.dF>0).sum()):,}  down {int((ev.dF<0).sum()):,}  stays {ev.stay_id.nunique():,}")
# how many have SpO2 within 1h before and 30-120 min after
sp = s[["stay_id", "charttime", "spo2"]]
ok = 0
for sid, g in ev.groupby("stay_id"):
    ss = sp[sp.stay_id == sid]
    for t in g.charttime:
        b = ss[(ss.charttime <= t) & (ss.charttime > t - pd.Timedelta("1h"))]
        a = ss[(ss.charttime > t + pd.Timedelta("30min")) & (ss.charttime <= t + pd.Timedelta("2h"))]
        ok += int(len(b) > 0 and len(a) > 0)
print(f"  ... with SpO2 in 1h before AND 30-120 min after: {ok:,}")
print("fraction of HFNC time with SpO2 in 92-96:", round(float(((s.spo2>=92)&(s.spo2<=96)).mean())*100,1),
      "% ; <88:", round(float((s.spo2<88).mean())*100,1), "% ; >98:", round(float((s.spo2>98).mean())*100,1), "%")
