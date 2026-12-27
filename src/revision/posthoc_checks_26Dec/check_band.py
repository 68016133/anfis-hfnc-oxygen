import pathlib
R=pathlib.Path(__file__).resolve().parent.parent
src=(R/'control_experiments.py').read_text().replace('pathlib.Path(__file__).resolve().parent.parent','pathlib.Path("%s")'%R.parent)
exec(src[:src.index('t0 = time.time()')])
pats=cohort(SEED,N_PATIENTS)
g=json.loads((OUT/"control_experiments.json").read_text())["pi_baseline_92_96"]["gains"]; print(g)
b=(88.0,92.0); X,Y=build_dataset(*b)
cf,_=train_ctrl(X,Y["fio2"],"fio2"); cq,_=train_ctrl(X,Y["flow"],"flow")
for n,f in {"ANFIS":lambda:anfis_controller(cf,cq),"M5":lambda:manual_controller(b,5.0),"M15":lambda:manual_controller(b,15.0),"I":lambda:pi_controller(b,g["kp"],g["ki"],g["kq"])}.items():
  r=run_arm(pats,f,b); v=np.array([x["in_band"] for x in r]); print(n,"median",np.median(v),"mean",v.mean(),"n>0",(v>0).sum(),"max",v.max(),"n>=50",(v>=50).sum(), "above band median",np.median([x["above_band"] for x in r]),flush=True)
