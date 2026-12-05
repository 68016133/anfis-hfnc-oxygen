"""Phase 1 of path B: HFNC cohort from full MIMIC-IV 3.1.

Builds an hourly table of every ICU stay while the patient is on high-flow nasal
cannula, with SpO2, RR, HR, set FiO2 and set flow, the patient-level split and
diagnosis groups. Output stays LOCAL (MIMIC data use agreement): it is written
next to this script under revision/mimic/, never into the paper folder.

Source extract: $MIMIC_DIR/hfnc_chartevents.csv.gz (chartevents for ICU stays
with any HFNC charting), written by extract_hfnc_chartevents.py.

    MIMIC_DIR=/path/to/mimiciv/3.1 python revision/build_mimic_cohort.py
"""
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

import os
M = pathlib.Path(os.environ.get("MIMIC_DIR", "mimiciv/3.1"))
OUT = pathlib.Path(__file__).resolve().parent / "mimic"
OUT.mkdir(exist_ok=True)

ITEMS = {226732: "device", 220277: "spo2", 220210: "rr", 220045: "hr",
         223835: "fio2", 223834: "flow"}
RANGES = {"spo2": (50, 100), "rr": (4, 60), "hr": (20, 250), "fio2": (21, 100), "flow": (5, 80)}

d = pd.read_csv(M / "hfnc_chartevents.csv.gz", usecols=["stay_id", "charttime", "itemid", "value", "valuenum"])
d = d[d.itemid.isin(ITEMS)].copy()
d["charttime"] = pd.to_datetime(d.charttime)
d["hour"] = d.charttime.dt.floor("h")

dev = (d[d.itemid == 226732].sort_values("charttime")
       .groupby(["stay_id", "hour"]).value.last().rename("device").reset_index())
num = d[d.itemid != 226732].copy()
num["var"] = num.itemid.map(ITEMS)
fi = num["var"] == "fio2"
num.loc[fi & (num.valuenum <= 1.0), "valuenum"] *= 100.0          # fraction -> %
for v, (lo, hi) in RANGES.items():
    bad = (num["var"] == v) & ~num.valuenum.between(lo, hi)
    num = num[~bad]
# within an hour: median of vitals; LAST value of the settings (what was in force)
vit = num[num["var"].isin(["spo2", "rr", "hr"])].pivot_table(
    index=["stay_id", "hour"], columns="var", values="valuenum", aggfunc="median")
st = (num[num["var"].isin(["fio2", "flow"])].sort_values("charttime")
      .pivot_table(index=["stay_id", "hour"], columns="var", values="valuenum", aggfunc="last"))
h = vit.join(st, how="outer").reset_index()

# device in force: carry forward up to 4 h
h = h.merge(dev, on=["stay_id", "hour"], how="left").sort_values(["stay_id", "hour"])
h["device"] = h.groupby("stay_id").device.ffill(limit=4)
h = h[h.device == "High flow nasal cannula"].copy()
# settings carry forward within the HFNC period (charted when changed / at checks), max 4 h
for c in ("fio2", "flow"):
    h[c + "_charted"] = h[c].notna()
    h[c] = h.groupby("stay_id")[c].ffill(limit=4)

# episodes: break when >4 h without HFNC
h["gap"] = h.groupby("stay_id").hour.diff().dt.total_seconds().div(3600)
h["episode"] = (h.gap.isna() | (h.gap > 4)).groupby(h.stay_id).cumsum()
h["t_h"] = (h.hour - h.groupby(["stay_id", "episode"]).hour.transform("min")).dt.total_seconds() / 3600

# identifiers, demographics, diagnoses
icu = pd.read_csv(M / "icu/icustays.csv.gz", usecols=["subject_id", "hadm_id", "stay_id", "first_careunit"])
pat = pd.read_csv(M / "hosp/patients.csv.gz", usecols=["subject_id", "gender", "anchor_age"])
h = h.merge(icu, on="stay_id", how="left").merge(pat, on="subject_id", how="left")

dx = pd.read_csv(M / "hosp/diagnoses_icd.csv.gz", usecols=["hadm_id", "icd_code", "icd_version"])
dx = dx[dx.hadm_id.isin(h.hadm_id.unique())]
code = dx.icd_code.astype(str)
v9, v10 = dx.icd_version == 9, dx.icd_version == 10
GROUPS = {
    "pneumonia": (v10 & code.str.match(r"^J1[2-8]")) | (v9 & code.str.match(r"^48[0-6]")),
    "covid19": v10 & code.str.startswith("U071"),
    "copd": (v10 & code.str.startswith("J44")) | (v9 & code.str.match(r"^(491|492|496)")),
    "heart_failure": (v10 & code.str.startswith("I50")) | (v9 & code.str.startswith("428")),
    "sepsis": (v10 & code.str.match(r"^(A40|A41|R652)")) | (v9 & code.str.match(r"^(038|99591|99592|78552)")),
    "ards": (v10 & code.str.startswith("J80")) | (v9 & code.str.startswith("51882")),
}
for g, m in GROUPS.items():
    h[g] = h.hadm_id.isin(dx.loc[m, "hadm_id"]).astype(int)


# patient-level split, deterministic and independent of row order
def split_of(sid):
    u = int(hashlib.sha256(f"ojemb-rev-{sid}".encode()).hexdigest(), 16) % 100
    return "train" if u < 70 else ("val" if u < 85 else "test")


h["split"] = h.subject_id.map(split_of)

cols = ["subject_id", "hadm_id", "stay_id", "episode", "hour", "t_h", "spo2", "rr", "hr",
        "fio2", "flow", "fio2_charted", "flow_charted", "gender", "anchor_age",
        "first_careunit", *GROUPS, "split"]
h = h[cols].sort_values(["stay_id", "episode", "hour"])
h.to_csv(OUT / "hfnc_hourly.csv.gz", index=False)

full = h.dropna(subset=["spo2", "rr", "fio2", "flow"])
summary = {
    "hours": int(len(h)), "hours_complete": int(len(full)),
    "stays": int(h.stay_id.nunique()), "subjects": int(h.subject_id.nunique()),
    "episodes": int(h.groupby(["stay_id", "episode"]).ngroups),
    "split_subjects": h.drop_duplicates("subject_id").split.value_counts().to_dict(),
    "split_hours_complete": full.split.value_counts().to_dict(),
    "groups_subjects": {g: int(h.loc[h[g] == 1, "subject_id"].nunique()) for g in GROUPS},
    "median_age": float(h.drop_duplicates("subject_id").anchor_age.median()),
    "female_pct": float((h.drop_duplicates("subject_id").gender == "F").mean() * 100),
    "medians": {c: float(full[c].median()) for c in ("spo2", "rr", "fio2", "flow")},
    "spo2_85_90_hours": int(full.spo2.between(85, 90, inclusive="left").sum()),
    "episode_hours_median": float(h.groupby(["stay_id", "episode"]).size().median()),
}
(OUT / "cohort_summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
