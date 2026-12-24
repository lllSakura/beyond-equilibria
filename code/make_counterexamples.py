import os, sys, json
os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '.')
import numpy as np, exp_rev_hetero as H, ibe_core as C, nets
def case(Y, g, norm, ahat):
    A,B,xh,Dg,S0 = H.parts(Y,g,norm,np.asarray(ahat,float))
    lam,_,_ = H.spec(Dg,S0)
    w = C.gbb_weights(A)
    A0,B0,xh0,Dg0,S00 = H.parts(Y,g,norm,np.ones(len(Y)))
    lam0,_,_ = H.spec(Dg0,S00)
    rho = xh/xh0
    k = Y.sum(1); q = k if norm=="deg" else xh0
    xi = (np.asarray(ahat)-1)
    return dict(a_c=2/lam[-1], a_red=2/(w@np.asarray(ahat)), ost_lo=2/(lam0[-1]*rho.max()), ost_hi=2/(lam0[-1]*rho.min()),
                kappa_min=lam[0], q_mean=float(q@xi/q.sum()), w_mean=float(w@xi), feasible=bool((xh>0).all()))
P3=np.array([[0,1,0],[1,0,1],[0,1,0.]])
T6=np.zeros((6,6))
for i,j in ((0,1),(1,2),(1,3),(3,4),(3,5)): T6[i,j]=T6[j,i]=1
out={}
out['path3_deg_g-0.5_(1,-2,1)*0.01']=case(P3,-0.5,'deg',1+0.01*np.array([1,-2,1]))
out['path3_deg_g-0.5_(-1,2,-1)*0.01']=case(P3,-0.5,'deg',1+0.01*np.array([-1,2,-1]))
out['path3_deg_g-0.5_(0.95,1,1)']=case(P3,-0.5,'deg',[0.95,1,1])
out['path3_deg_g-0.2_(-1,1,-1)*0.01']=case(P3,-0.2,'deg',1+0.01*np.array([-1,1,-1]))
out['path3_raw_A=-0.375Y_(0.98,1.02,0.98)']=case(P3,-0.375*np.mean(P3.sum(1)),'raw',[0.98,1.02,0.98])
for s in (1e-4,1e-3,1e-2,0.05,0.1):
    out[f'tree6_deg_g-0.05_sigma{s:g}']=case(T6,-0.05,'deg',1+s*np.array([-0.5,1,-0.5,1,-0.5,-0.5]))
json.dump(out,open('results/tables_rev/hetero_counterexamples.json','w'),indent=1)
for k,v in out.items(): print(k, {a:round(b,6) if isinstance(b,float) else b for a,b in v.items()})
