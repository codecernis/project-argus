import sys,warnings; warnings.filterwarnings('ignore'); from sim import *; from multiprocessing import Pool; from statistics import NormalDist
Phi=NormalDist().cdf
# A hunt: recipes are price rules "hold when w.features > c"; each child mutates a parent. Scored on 32 open tickers, 18y.
T=20*D; TO=18*D; W=300
def feats(r,v,x):
    c=np.cumsum(np.vstack([np.zeros((1,48)),r]),0)          # log price; row t = known at close t-1, earns r[t]
    n=len(r); F=[]
    ret=lambda L:(c[W:n]-c[W-L:n-L])
    def roll(L): cs=np.cumsum(np.vstack([np.zeros((1,48)),r*r]),0); return np.sqrt((cs[W:n]-cs[W-L:n-L])/L)
    vol=roll(63)
    for L in (5,21,63,126,250): F.append(ret(L)/(vol*L**.5))
    avg=np.cumsum(c,0)
    for L in (20,50,100,200): F.append((c[W:n]-(avg[W:n]-avg[W-L:n-L])/L)/(vol*L**.5)*1.7)
    F.append(3*np.log(roll(21)/roll(250))); F.append(3*np.log(roll(63)/roll(250)))
    F.append(x[W:n]) # an outside signal: pure noise in null worlds, predictive in planted ones
    return np.stack(F).astype(np.float32)
NF=12
def child(rng,p=None):
    if p is None:
        w=np.zeros(NF,np.float32); i=rng.choice(NF,rng.integers(1,4),False); w[i]=rng.normal(size=len(i)); return w,np.float32(rng.normal()*.5*np.linalg.norm(w)-.3*np.linalg.norm(w))
    w,c=p[0].copy(),p[1]; k=rng.integers(3)
    if k==0: c=c+rng.normal()*.3*np.linalg.norm(w)
    else: i=rng.integers(NF); w[i]=0 if (k==2 and w[i]!=0 and (w!=0).sum()>1) else rng.normal()
    return w,np.float32(c)
def one(a):
    seed,edge,M,breed,g,k=a; rng=np.random.default_rng(seed); n=T+W
    z,v=shocks(rng,n,g,k); x=latent(rng,n,g,k,60)
    m=.4/D**.5+edge*x/D**.5          # conditional Sharpe constant in null: volatility timing gains nothing
    r=(.01*v*(z+m)).astype(np.float32); F=feats(r,v,x); r=r[W:]
    hs=r.std(0); ho=sharpe(r); hu=ho; O=~HID
    pop=[];sc=[];dd=[];Hs=[]
    nb=T//21
    for i in range(M):
        par=None
        if breed and i>=M//5 and rng.random()<.8:
            top=np.argsort(sc)[-10:]; par=pop[rng.choice(top)]
        for _ in range(50):
            q=child(rng,par); h=(np.tensordot(q[0],F,1)>q[1]).astype(np.float32)
            if .2<h.mean()<.97: break
        s=h*r-np.abs(np.diff(h,axis=0,prepend=h[:1]))*5e-4
        so=s[:TO,O].std(0)+1e-9; sc.append(((s[:TO,O].mean(0)/so-r[:TO,O].mean(0)/r[:TO,O].std(0)).mean())*D**.5); pop.append(q)
        d=(s/(s.std(0)+1e-9)-r/hs).mean(1); dd.append(d[:nb*21].reshape(nb,21).sum(1))
    b=int(np.argmax(sc)); q=pop[b]; h=(np.tensordot(q[0],F,1)>q[1]).astype(np.float32)
    s=h*r-np.abs(np.diff(h,axis=0,prepend=h[:1]))*5e-4
    ss=np.where(s.std(0)>0,sharpe(s),0); d=ss-ho
    c1=(s[:,HID].sum(0)>0).mean()>.5 and d[HID].mean()>0
    c3=(s[TO:].mean(0)/(s[TO:].std(0)+1e-9)>r[TO:].mean(0)/r[TO:].std(0)).mean()>.5
    real,cp=shuffle_z(h[:,HID],r[:,HID],rng); zz=(real-cp.mean())/cp.std()
    # control: the same recipe on hidden tickers from an unrelated history
    z,v=shocks(rng,n,g,k); x2=latent(rng,n,g,k,60); r2=(.01*v*(z+.4/D**.5+edge*x2/D**.5)).astype(np.float32); F2=feats(r2,v,x2); r2=r2[W:]
    h2=(np.tensordot(q[0],F2,1)>q[1]).astype(np.float32); a2,c2=shuffle_z(h2[:,HID],r2[:,HID],rng); zi=(a2-c2.mean())/c2.std()
    # Reality check on the whole log: 48-ticker difference series, months resampled jointly in blocks of 6
    X=np.array(dd); t=X.mean(1)/X.std(1)*nb**.5; Xc=X-X.mean(1,keepdims=True)
    R=1000; st=rng.integers(0,nb,(R,nb//6+1)); idx=((st[:,:,None]+np.arange(6))%nb).reshape(R,-1)[:,:nb]
    mx=np.empty(R)
    for j in range(R): Y=Xc[:,idx[j]]; mx[j]=(Y.mean(1)/(Y.std(1)+1e-9)).max()*nb**.5
    rc=(1+(mx>=t[b]).sum())/(R+1)
    C=np.atleast_2d(np.corrcoef(X)); lam=np.linalg.eigvalsh(C); neff=lam.sum()**2/(lam**2).sum(); 
    # tries implied by the bootstrap max: N such that P(max of N normals < q95)=.95
    q95=np.quantile(mx,.95); nimp=np.log(.95)/np.log(Phi(q95))
    recent=X[b,-24:]; tr=recent.mean()/recent.std(ddof=1)*24**.5
    return [sc[b],d[HID].mean(),c1,zz,c3,t[b],rc,neff,nimp,(C[np.triu_indices(M,1)].mean() if M>1 else 1),tr,zi]
if __name__=="__main__":
    R=int(sys.argv[1]); q=NormalDist().inv_cdf
    print("edge M breed | open d, hidden d | FULL EXAM k=1 | cond2 only p<.5% p<5% | cond1&2 .5% | 1&2 Bonf(.5%/M) | c3 | naive t48>2.33 | RC p<.05 p<.01 | neff nimp avgcorr | last2y t>1.65")
    with Pool(4) as pool:
        for e,M,br,g,k in ((0,1,0,.2,.5),(0,100,1,.2,.5),(0,400,1,.2,.5),(0,1,0,.4,.65),(0,100,1,.4,.65),(0,400,1,.4,.65),(.5,100,1,.2,.5),(.8,100,1,.2,.5),(1.2,100,1,.2,.5)):
            x=np.array(pool.map(one,[(i,e,M,br,g,k) for i in range(R if M<400 else R//2)],chunksize=2),float); c1=x[:,2]>0; c3=x[:,4]>0; z=x[:,3]; f=lambda y:'%.3f'%y.mean()
            print(e,M,br,g,'|',f(x[:,0]),f(x[:,1]),'|',f(c1&c3&(z>2.576)),'|',f(z>2.576),f(z>1.645),'|',f(c1&(z>2.576)),'|',f(c1&(z>q(1-.005/M))),'|',f(c3),'|',f(x[:,5]>2.33),'|',f(x[:,6]<.05),f(x[:,6]<.01),'| %.1f %.1f %.2f'%tuple(np.median(x[:,7:10],0)),'|',f(x[:,10]>1.65),'| indep hidden p<.5% p<5%',f(x[:,11]>2.576),f(x[:,11]>1.645),'mean z shared/indep %.2f %.2f'%(z.mean(),x[:,11].mean()),flush=True)
