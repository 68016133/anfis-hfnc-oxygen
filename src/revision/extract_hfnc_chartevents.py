"""Extract chartevents for every ICU stay with high-flow nasal cannula charting.

Reads $MIMIC_DIR/icu/chartevents.csv.gz (MIMIC-IV v3.1, PhysioNet credentialed
access) in chunks and writes $MIMIC_DIR/hfnc_chartevents.csv.gz, the input of
build_mimic_cohort.py. Only the item ids used downstream are kept. The output is
MIMIC data and must not be redistributed.

    MIMIC_DIR=/path/to/mimiciv/3.1 python revision/extract_hfnc_chartevents.py
"""
import os
import pathlib

import pandas as pd

M = pathlib.Path(os.environ.get("MIMIC_DIR", "mimiciv/3.1"))
SRC = M / "icu" / "chartevents.csv.gz"
OUT = M / "hfnc_chartevents.csv.gz"
DEVICE = 226732                     # O2 delivery device(s)
ITEMS = [DEVICE, 220277, 220210, 220045, 223835, 223834]
COLS = ["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "value", "valuenum"]
CHUNK = 5_000_000

# pass 1: stays with any HFNC charting
stays = set()
for c in pd.read_csv(SRC, usecols=["stay_id", "itemid", "value"], chunksize=CHUNK):
    c = c[(c.itemid == DEVICE) & c.value.str.contains("High flow nasal cannula", case=False, na=False)]
    stays.update(c.stay_id.dropna().astype(int))
print(f"{len(stays)} ICU stays with HFNC charting")

# pass 2: the selected items for those stays
first = True
for c in pd.read_csv(SRC, usecols=COLS, chunksize=CHUNK):
    c = c[c.stay_id.isin(stays) & c.itemid.isin(ITEMS)]
    c.to_csv(OUT, mode="w" if first else "a", header=first, index=False, compression="gzip")
    first = False
print(f"wrote {OUT}")
