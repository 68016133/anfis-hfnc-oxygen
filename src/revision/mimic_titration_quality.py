"""Contribution 2: quality of real-world manual HFNC titration in MIMIC-IV 3.1.

Descriptive, all patients (no model is fitted, so no split is needed). Hourly
resolution: SpO2 is charted ~hourly, settings when changed or checked (carried
forward <= 4 h in build_mimic_cohort.py). Times are therefore in whole hours and
are upper bounds on the true response time by up to one charting interval.

  * SpO2 distribution while on HFNC, per patient (median of per-patient %)
  * how often FiO2 / flow are changed (>= 5 points / >= 5 L/min, per 24 h)
  * response to desaturation: from the first hour SpO2 < 90 % in a run, hours
    until FiO2 or flow is raised (censored at 4 h)
  * delayed weaning: from the first hour SpO2 > 96 % with FiO2 >= 50 %, hours
    until FiO2 is lowered (censored at 6 h)
  * by diagnosis group

    python revision/mimic_titration_quality.py
"""
import json
import pathlib

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
GROUPS = ["pneumonia", "covid19", "copd", "heart_failure", "sepsis", "ards"]
h = pd.read_csv(HERE / "mimic" / "hfnc_hourly.csv.gz", parse_dates=["hour"])
h = h.dropna(subset=["spo2"]).sort_values(["stay_id", "episode", "hour"]).reset_index(drop=True)
key = ["stay_id", "episode"]
g = h.groupby(key)
h["dF"] = g.fio2.diff()
h["dQ"] = g.flow.diff()
h["gap_h"] = g.hour.diff().dt.total_seconds() / 3600


def per_patient(df, cond):
    s = df.assign(c=cond).groupby("subject_id").c.mean() * 100
    return {"median": float(s.median()), "iqr": [float(s.quantile(.25)), float(s.quantile(.75))],
            "pooled": float(cond.mean() * 100)}


def summarise(df):
    out = {"patients": int(df.subject_id.nunique()), "hours": int(len(df))}
    sp = df.spo2
    out["in_92_96"] = per_patient(df, sp.between(92, 96))
    out["below_88"] = per_patient(df, sp < 88)
    out["below_90"] = per_patient(df, sp < 90)
    out["above_96"] = per_patient(df, sp > 96)
    out["above_98"] = per_patient(df, sp > 98)
    out["hyperoxic_on_high_fio2"] = per_patient(df, (sp > 96) & (df.fio2 >= 50))

    # change frequency per 24 h of HFNC
    hrs = df.groupby("subject_id").size()
    chF = df.assign(c=df.dF.abs() >= 5).groupby("subject_id").c.sum()
    chQ = df.assign(c=df.dQ.abs() >= 5).groupby("subject_id").c.sum()
    out["fio2_changes_per_24h"] = float((chF / hrs * 24).median())
    out["flow_changes_per_24h"] = float((chQ / hrs * 24).median())

    # event-based response times
    def response(start_cond, act_cond, horizon):
        times = []
        for _, e in df.groupby(key, sort=False):
            sc = start_cond(e).to_numpy(); ac = act_cond(e).to_numpy()
            t = ((e.hour - e.hour.iloc[0]).dt.total_seconds() / 3600).to_numpy()
            prev = np.r_[False, sc[:-1]]
            for i in np.where(sc & ~prev)[0]:           # first hour of each run
                later = np.where(ac[i + 1:] & (t[i + 1:] - t[i] <= horizon))[0]
                times.append(t[i + 1 + later[0]] - t[i] if len(later) else np.inf)
        a = np.array(times)
        if not len(a):
            return {"events": 0}
        return {"events": int(len(a)),
                "acted_within_1h_pct": float((a <= 1).mean() * 100),
                "acted_within_2h_pct": float((a <= 2).mean() * 100),
                f"not_acted_within_{horizon}h_pct": float(np.isinf(a).mean() * 100),
                "median_h_if_acted": float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else None}

    out["desaturation_response"] = response(
        lambda e: e.spo2 < 90, lambda e: (e.dF >= 5) | (e.dQ >= 5), 4)
    # sensitivity: desaturation sustained over two consecutive charted hours (less likely artefact)
    out["sustained_desaturation_response"] = response(
        lambda e: (e.spo2 < 90) & (e.spo2.shift(-1) < 90), lambda e: (e.dF >= 5) | (e.dQ >= 5), 4)
    out["sustained_below_88_response"] = response(
        lambda e: (e.spo2 < 88) & (e.spo2.shift(-1) < 88), lambda e: (e.dF >= 5) | (e.dQ >= 5), 4)
    out["delayed_weaning"] = response(
        lambda e: (e.spo2 > 96) & (e.fio2 >= 50), lambda e: e.dF <= -5, 6)
    return out


res = {"all": summarise(h)}
for grp in GROUPS:
    res[grp] = summarise(h[h[grp] == 1])
(HERE / "mimic_titration_quality.json").write_text(json.dumps(res, indent=2))

a = res["all"]
print(f"patients {a['patients']}, hours {a['hours']}")
for k in ("in_92_96", "below_88", "below_90", "above_96", "above_98", "hyperoxic_on_high_fio2"):
    v = a[k]; print(f"  {k:<24} per-patient median {v['median']:5.1f}% [{v['iqr'][0]:.1f}-{v['iqr'][1]:.1f}]  pooled {v['pooled']:.1f}%")
print(f"  FiO2 changes /24h (median per patient) {a['fio2_changes_per_24h']:.1f};  flow {a['flow_changes_per_24h']:.1f}")
print("  desaturation <90 % ->", a["desaturation_response"])
print("  SpO2>96 on FiO2>=50 ->", a["delayed_weaning"])
print("  sustained <90 (2 h) ->", a["sustained_desaturation_response"])
print("  sustained <88 (2 h) ->", a["sustained_below_88_response"])
print("\nby group: in-band median / <88 median / no escalation within 4h after desat / no wean within 6h")
for grp in GROUPS:
    v = res[grp]
    print(f"  {grp:<14} n={v['patients']:>5}  {v['in_92_96']['median']:5.1f}  {v['below_88']['median']:4.1f}"
          f"  {v['desaturation_response'].get('not_acted_within_4h_pct', float('nan')):5.1f}%"
          f"  {v['delayed_weaning'].get('not_acted_within_6h_pct', float('nan')):5.1f}%")
