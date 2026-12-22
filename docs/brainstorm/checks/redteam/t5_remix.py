from common import *
c,r,div,rf=load(); W=windows(c.index); ix=c.index; r0=r[1:]
def stats(R): # list of return paths: 260 warm-up days then the run
    o=[]
    for x in R:
        p=pd.Series(100*np.cumprod(1+x)); s=signals(p,x); y=x[260:]; g=np.r_[1,np.cumprod(1+y)]; pk=np.maximum.accumulate(g); u=g/pk-1; lo=u.argmin(); top=g[:lo+1].argmax()
        uw=0;m=0
        for v in u<0: uw=uw+1 if v else 0; m=max(m,uw)
        row=dict(dd=u.min(),fall_days=lo-top,under=m,g=g[-1],n=(u<0).size,vc=np.corrcoef(abs(y[21:]),abs(y[:-21]))[0,1])
        for k in('ma','mom','vol'):
            e=s[k].shift(2).fillna(0).to_numpy()[260:]; z=e*y; d,h=maxdd(z[:,None]); row['d_'+k]=d[0]; row['g_'+k]=h[0]; b=e.mean(); dm,gm=maxdd((b*y)[:,None]); row['s_'+k]=d[0]>dm[0]; row['a_'+k]=np.log(h[0]/gm[0])
        o.append(row)
    return pd.DataFrame(o)
def show(n,o,ref=None):
    print(f'{n:9s} >20% {(o.dd<-.2).mean():.0%} >30% {(o.dd<-.3).mean():.0%} >40% {(o.dd<-.4).mean():.0%} med {o.dd.median():.0%} | peak-to-low days med {o.fall_days.median():.0f} | longest underwater yrs med {o.under.median()/252:.1f}, underwater >5y {(o.under>1260).mean():.0%} | |r| corr at 21d {o.vc.median():.2f}')
    for k in('ma','mom','vol'):
        b=o[o.dd<-.3]; print(f'     {k}: more money than hold {(o["g_"+k]>o.g).mean():.0%} smaller fall {(o["d_"+k]>o.dd).mean():.0%} | v constant mix same exposure: smaller fall {o["s_"+k].mean():.0%}, median money edge {np.expm1(o["a_"+k].median()):+.0%} | in runs with >30% fall: its fall / hold fall {(b["d_"+k]/b.dd).median():.2f}')
real=[r[a+1-260:a+1+2520] for a,b,_ in W if a+1+2520<=len(r)]; show('REAL',stats(real))
for name,L in(('1 mo',21),('3 mo',63),('6 mo',126),('12 mo',252)):
    rng=np.random.default_rng(L); P=[]
    for _ in range(1000):
        s=rng.integers(0,len(r0)-L,2780//L+2); P.append(np.concatenate([r0[a:a+L] for a in s])[:2780])
    show(name,stats(P))
# natural noise: real history itself resampled in 10y pieces is ~9.7 runs; show era-by-era spread
S=stats(real); S['y']=[a.year for a0,b,a in W if a0+1+2520<=len(r)]
print(S.groupby(pd.cut(S.y,[1928,1945,1960,1975,1990,2017])).agg(dd20=('dd',lambda x:(x<-.2).mean()),med=('dd','median'),under=('under',lambda x:x.median()/252)).round(2))
