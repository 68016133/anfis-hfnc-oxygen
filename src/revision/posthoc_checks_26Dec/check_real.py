import pathlib
R=pathlib.Path(__file__).resolve().parent.parent
src=(R/'real_estimation.py').read_text().replace('pathlib.Path(__file__).resolve().parent.parent','pathlib.Path("%s")'%R.parent)
i=src.index('(OUT / "real_estimation.json").write_text')
full=src[:i].replace('for _ in range(500)','for _ in range(2)')
exec(full)
a=pd.read_csv(OUT/"mimic"/"hfnc_hourly.csv.gz")
print("all patients",a.subject_id.nunique(),"with >=1 complete",h.subject_id.nunique(),"complete hours",len(h))
for s in("train","val","test"): print(s,a[a.split==s].subject_id.nunique(),h[h.split==s].subject_id.nunique())
sp=a.dropna(subset=['spo2']);print("spo2 pts",sp.subject_id.nunique(),len(sp))
t=a[a.split=="test"]; miss=t[~t.subject_id.isin(te.subject_id)]
g=miss.groupby('subject_id')
print("31:",g.ngroups,"hours",len(miss),"median hours",g.size().median())
print("never charted:",{c:int((g[c].count()==0).sum()) for c in("spo2","rr","fio2","flow")})
print(g[["spo2","rr","fio2","flow"]].count().gt(0).value_counts())
for t_ in("flow","fio2"):
  y=te[t_].to_numpy(np.float32)
  msk={gr:te[gr].to_numpy()==1 for gr in GROUPS}; msk["85-90"]=te.spo2.between(85,90,inclusive="left").to_numpy(); msk["all"]=np.ones(len(te),bool)
  for gr,m in msk.items():
    mu=preds[(t_,"Training-set mean")][m]
    print(t_,gr,int(m.sum()),{n[:22]:(round(met(p[m],y[m])["r2"],3), round(1-float(((p[m]-y[m])**2).sum()/((mu-y[m])**2).sum()),3)) for (tt,n),p in preds.items() if tt==t_})
