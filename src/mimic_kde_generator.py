"""
Generate ANFIS training data (SpO2, RR -> Flow, FiO2) for HFNC control.

Method 2 (distribution-based) + stratified sampling:
  1) Extract real paired (SpO2, RR) from MIMIC-IV demo.
  2) Learn joint distribution P(SpO2, RR) per SpO2 stratum via KDE (Gaussian kernel).
  3) Draw NEW (SpO2, RR) samples with STRATIFIED sampling across SpO2 strata, so the
     clinically relevant hypoxemic range (SpO2 85-92%) -- under-represented in routinely
     monitored ICU data -- is adequately covered.
  4) Assign Flow/FiO2 targets via rule-based HFNC mapping (lower SpO2 -> more support).
"""
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde

RNG=np.random.default_rng(42)
ICU="mimic-iv-clinical-database-demo-2.2/icu/chartevents.csv"
SPO2_ID,RR_ID=220277,220210
ce=pd.read_csv(ICU,usecols=["stay_id","charttime","itemid","valuenum"])
spo2=ce[ce.itemid==SPO2_ID][["stay_id","charttime","valuenum"]].rename(columns={"valuenum":"SpO2"})
rr  =ce[ce.itemid==RR_ID  ][["stay_id","charttime","valuenum"]].rename(columns={"valuenum":"RR"})
pairs=spo2.merge(rr,on=["stay_id","charttime"]).dropna()
pairs=pairs[pairs.SpO2.between(70,100)&pairs.RR.between(5,45)]
real=pairs[["SpO2","RR"]].values
print(f"Real paired (SpO2,RR): {len(real)}")

# strata + balanced target (emphasize hypoxemic vs raw MIMIC which is ~1.5% there)
STRATA=[(85,90),(90,94),(94,97),(97,100.001)]
FRAC=[0.25,0.25,0.25,0.25]
kdes=[gaussian_kde(real[(real[:,0]>=lo)&(real[:,0]<hi)].T) for lo,hi in STRATA]

def rule_flow(s,r): return np.clip(48-2.0*(s-86)+0.30*(r-18),30,60)
def rule_fio2(s,r): return np.clip(62-2.8*(s-86)+0.40*(r-18),40,100)

def sample(N):
    S=[];R=[]
    for (lo,hi),f,k in zip(STRATA,FRAC,kdes):
        m=int(round(N*f)); syn=k.resample(m,seed=RNG)
        s=np.clip(syn[0],lo,min(hi,100)); r=np.clip(syn[1],10,35)
        S.append(s);R.append(r)
    return np.concatenate(S),np.concatenate(R)

for N in [10000,50000,100000]:
    s,r=sample(N)
    flow=rule_flow(s,r)+RNG.normal(0,1.0,len(s)); fio2=rule_fio2(s,r)+RNG.normal(0,2.0,len(s))
    df=pd.DataFrame({"SpO2":s.round(1),"RR":r.round(0).astype(int),"Flow":flow.round(1),"FiO2":fio2.round(1)})
    df.to_csv(f"mimic_kde_dataset_{N}.csv",index=False)
    d=df
    dist={f"{lo}-{hi if hi<100 else 100}":round(((d.SpO2>=lo)&(d.SpO2<hi)).mean()*100) for lo,hi in STRATA}
    print(f"N={N:6}: Flow {flow.mean():.1f}±{flow.std():.1f}  FiO2 {fio2.mean():.1f}±{fio2.std():.1f}  | SpO2 dist% {dist}")
