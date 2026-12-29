import warnings; warnings.filterwarnings('ignore')
from sim import *; from multiprocessing import Pool
def one(a):
    seed,mode=a; rng=np.random.default_rng(seed); T=20*D+300
    z,v=shocks(rng,T,.2,.5); mu=.4/D**.5
    r=(.01*(v*z+(mu if mode=='flat' else mu*v))).astype(np.float32)
    cs=np.cumsum(np.vstack([np.zeros((1,48)),r*r]),0); s21=np.sqrt((cs[300:T]-cs[279:T-21])/21)*D**.5; r=r[300:]
    out=[]
    vt=np.minimum(1,.10/s21)
    calm=(s21<.16).astype(float)
    def net(h): return h*r-np.abs(np.diff(h,axis=0,prepend=h[:1]))*5e-4
    c=net(vt)
    def t(x,y):
        d=(x/x.std(0)-y/y.std(0)).mean(1); b=d[:len(d)//21*21].reshape(-1,21).sum(1); return b.mean()/b.std(ddof=1)*len(b)**.5
    for h in (vt,calm):
        s=net(h); d=(sharpe(s)-sharpe(r)); re,cp=shuffle_z(h[:,HID].astype(np.float32),r[:,HID],rng)
        out+=[d.mean(),d[HID].mean()>0 and (1+(cp>=re).sum())/2001<.005,t(s,r)>2.33,t(s,c)>2.33 if h is calm else np.nan]
    return out
if __name__=="__main__":
    with Pool(4) as p:
        for m in('flat','scaled'): print(m,'steady[d,exam1&2,t vs hold,-] calm[d,exam1&2,t vs hold,t vs steady]',np.round(np.mean(np.array(p.map(one,[(i,m) for i in range(400)]),float),0),3))
