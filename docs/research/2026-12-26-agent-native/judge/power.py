import sys; from sim import *; from multiprocessing import Pool
P=.65; C=-0.3853  # threshold so state on 65%
def one(a):
    seed,edge,g,k,yrs=a; rng=np.random.default_rng(seed); T=yrs*D+10*D  # last 10y = forward
    z,v=shocks(rng,T,g,k); S=(latent(rng,T,g,k,60)>C).astype(np.float32)
    m1=.4 if edge is None else (.4+edge)/P**.5; m0=(.4-P*m1)/(1-P)
    r=.01*v*(z+(S*m1+(1-S)*m0)/D**.5)
    r=r.astype(np.float32); c=5e-4; s=S*r-np.abs(np.diff(S,axis=0,prepend=S[:1]))*c
    Y=yrs*D; sr=sharpe(s[:Y][:,HID]); hr=sharpe(r[:Y][:,HID])
    c1=(s[:Y][:,HID].sum(0)>0).mean()>.5 and sr.mean()>hr.mean()
    real,cp=shuffle_z(S[:Y][:,HID],r[:Y][:,HID],rng); p=(1+(cp>=real).sum())/(len(cp)+1); zz=(real-cp.mean())/cp.std()
    L=slice(Y-2*D,Y); c3=(sharpe(s[L])>sharpe(r[L])).mean()>.5
    d=(s/s[:Y].std(0)-r/r[:Y].std(0)); 
    def t(x): b=x[:len(x)//21*21].reshape(-1,21).sum(1); return b.mean()/b.std(ddof=1)*len(b)**.5
    b48=d.mean(1); fwd=[t(b48[Y:Y+n*D]) for n in (1,2,3,5,10)]
    return [c1,p,zz,c3,t(b48[:Y]),t(d[:Y][:,HID].mean(1)),(sr-hr).mean()]+fwd
if __name__=="__main__":
    R=int(sys.argv[1])
    print("corr edge | realised | c1 | shuf<.005 c1&2 | all3 k=1 k=3 k=10 | 48basket t>2.33 t>3 | fwd P(>0) 1y 2y 3y 5y 10y | fwd P(t>1.65) 1,2,3,5,10")
    with Pool(4) as pool:
        for g,k,y in ((.2,.5,20),(.4,.65,20),(.2,.5,10)):
            for e in (None,0,.1,.2,.3,.4,.5,.7):
                x=np.array(pool.map(one,[(i,e,g,k,y) for i in range(R)],chunksize=5),float)
                c1,p,z,c3=x[:,0]>0,x[:,1],x[:,2],x[:,3]>0
                from statistics import NormalDist as ND
                q=lambda k:ND().inv_cdf(1-.01/(k*(k+1)))
                print(g,k,y,e,'| %.2f'%x[:,6].mean(),'| %.2f'%c1.mean(),'| %.3f'%(c1&(p<.005)).mean(),'|',*['%.3f'%(c1&(z>q(j))&c3).mean() for j in (1,3,10)],'| c3 %.2f'%c3.mean(),'|',*['%.3f'%(x[:,4]>c).mean() for c in (2.33,3)],'|',*['%.2f'%(x[:,7+i]>0).mean() for i in range(5)],'|',*['%.2f'%(x[:,7+i]>1.65).mean() for i in range(5)],flush=True)
