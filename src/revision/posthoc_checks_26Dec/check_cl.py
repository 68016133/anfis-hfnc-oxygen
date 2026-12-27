import re,pathlib,json,sys
R=pathlib.Path(__file__).resolve().parent.parent
src=(R/'final_closed_loop.py').read_text()
src=src[:src.index('out = {"test_seed"')]
src=src.replace('pathlib.Path(__file__).resolve().parent','pathlib.Path("%s")'%R)
exec(src)
def run2(P,ctrl,manual=False,seed=77):
    g=globals()
    if manual: g["RATE_F"],g["RATE_Q"]=1e6,1e6
    S,F,Q=simulate(P,ctrl,seed,return_q=True); g["RATE_F"],g["RATE_Q"]=2.2,1.2
    S,F,Q=S.numpy(),F.numpy(),Q.numpy()
    return dict(ib=((S>=92)&(S<=96)).mean(1)*100,b90=(S<90).mean(1)*100,tvf=np.abs(np.diff(F,axis=1)).sum(1),tvq=np.abs(np.diff(Q,axis=1)).sum(1),F=F,Q=Q,S=S)
def pi_true(Kp,Ki,tau):   # dF = Kp*(e-e_prev)+Ki*e*dt, expressed as rate
    def c(ms,mr,f,q,st):
        a=DT/(tau+DT) if tau>0 else 1.0
        st["y"]=ms if "y" not in st else st["y"]+a*(ms-st["y"])
        e=94.0-st["y"]; de=e-st.get("ep",e); st["ep"]=e
        return Kp*de/DT+Ki*e, torch.zeros_like(e)
    return c
anf=lambda: anfis_ctrl(load_paper("fio2"),load_paper("flow"))
with torch.no_grad():
  for sim,fl in (("off",1.0),("on",0.6)):
    pm.SHUNT_FLOOR_FRACTION=fl
    tune=cohort(7,100,det_frac=0.0); test=cohort(TEST_SEED,N_TEST,det_frac=0.0)
    for nz in (0.0,1.5):
      globals()["NOISE"]=nz
      A=run2(test,anf())
      print("=====",sim,"noise",nz)
      def show(n,r):
        d=A['ib']-r['ib']
        print(f"{n:28s} mean {r['ib'].mean():.3f} med {np.median(r['ib']):.2f} <90mean {r['b90'].mean():.3f} TVF med {np.median(r['tvf']):.2f} TVQ med {np.median(r['tvq']):.2f} TV med {np.median(r['tvf']+r['tvq']):.2f} W/L/T {(d>0).sum()}/{(d<0).sum()}/{(d==0).sum()} meandiff {d.mean():.3f}")
      show("ANFIS",A)
      for k in (0.2,0.3,0.5,0.75,1.0,1.5,2.0):
        tm=run2(tune,pi_ctrl(k,0,0,1.0))['ib']; r=run2(test,pi_ctrl(k,0,0,1.0)); show(f"I k={k} (tune {np.median(tm):.2f})",r)
      best=None
      for Kp in (0,0.5,1,2,3,5):
        for Ki in (0.2,0.3,0.5,0.75,1.0,1.5,2.0):
          t=np.median(run2(tune,pi_true(Kp,Ki,1.0))['ib'])
          if best is None or t>best[0]: best=(t,Kp,Ki)
          if Kp>0 and (nz==0) and sim=="off" and Ki in(0.5,1.0): pass
      bp=None
      for Kp in (0.5,1,2,3,5):
        for Ki in (0.2,0.3,0.5,0.75,1.0,1.5,2.0):
          t=np.median(run2(tune,pi_true(Kp,Ki,1.0))['ib'])
          if bp is None or t>bp[0]: bp=(t,Kp,Ki)
      print("best incl Kp=0",best,"best true PI",bp); show("true PI best",run2(test,pi_true(bp[1],bp[2],1.0)))
      M={}
      for iv in (5,15,30,60):
        M[iv]=run2(test,man_ctrl(iv),manual=True); show(f"manual {iv}",M[iv])
      w={iv:np.sign(A['ib']-M[iv]['ib']) for iv in M}
      print("same sign vector 15=30:",(w[15]==w[30]).all(),"30=60:",(w[30]==w[60]).all(), "ties both 100%:",[(int(((A['ib']==M[i]['ib'])&(A['ib']==100)).sum()),int(((A['ib']==M[i]['ib'])&(A['ib']==0)).sum()),int((A['ib']==M[i]['ib']).sum())) for i in M])
      if sim=="off" and nz==0:
        j=int(np.argmax(M[5]['tvf'])); print("example patient",j,"manual F first 3 change:",[ (k,float(M[5]['F'][j][k-1]),float(M[5]['F'][j][k])) for k in range(1,len(M[5]['F'][j])) if M[5]['F'][j][k]!=M[5]['F'][j][k-1]][:3])
        # raw vs clamped command, I controller k=1
        P=test; log=[]
        base=pi_ctrl(1.0,0,0,1.0)
        def c(ms,mr,f,q,st):
            rf,rq=base(ms,mr,f,q,st); log.append((rf.clone(),f.clone())); return rf,rq
        simulate(P,c,77,return_q=True)
        L=torch.stack([a for a,_ in log],1); k=int(torch.argmax(L.max(1).values)); t=int(torch.argmax(L[k]))
        print("I k=1: max raw rate",float(L[k,t]),"patient",k,"step",t,"F before",float(log[t][1][k]),"share of steps beyond 2.2:",float((L.abs()>2.2).float().mean()))
        x=[];ac=anf()
        def c2(ms,mr,f,q,st):
            rf,rq=ac(ms,mr,f,q,st); x.append((rf.abs().max().item(),rq.abs().max().item())); return rf,rq
        simulate(P,c2,77,return_q=True); print("ANFIS max |rate|",max(a for a,_ in x),max(b for _,b in x))
