from common import *
import sys
inc='income' in sys.argv; c,r,rf,st,W,K=setup(inc); print('INCOME' if inc else 'PRICE ONLY',len(W))
B=['nothing','sell_fast','sell_late','halve','halve_forever','buy']
for plan,w0 in(('hold',.7),('mix3',.7),('hold',.5)):
    S=mat(st[plan],W); X={b:run(S,K['F'],K['P'],K['Q'],K['L'],w0,b) for b in B}
    dd=np.array([X[b][0] for b in B]); g=np.array([X[b][1] for b in B]); hit=X['nothing'][2]>0
    print(f'\nplan {plan} {w0:.0%}, runs with a pause {hit.mean():.2f}')
    for i,b in enumerate(B): print(f'  {b:14s} median fall {np.median(dd[i]):.1%} p10 fall {np.percentile(dd[i],10):.1%} median x{np.median(g[i]):.2f} p10 x{np.percentile(g[i],10):.2f} | v nothing: more money {(g[i]>g[0]+1e-9)[hit].mean():.0%} smaller fall {(dd[i]>dd[0]+1e-9)[hit].mean():.0%}')
    for lim in(.15,.20,.25,.30,.40):
        ok=dd>=-lim; sc=np.where(ok,10+g,dd) # inside limit first, then money; if none inside, least bad fall
        best=sc.argmax(0); print(f'  limit {lim:.0%}: kept',dict(zip(B,ok.mean(1).round(2).tolist())),'best',dict(zip(B,[round(float((best==i)[hit].mean()),2) for i in range(len(B))])))
    lg=np.log(g[:,hit]); print('  spread: sd of log money across start dates',lg.mean(0).std().round(2),'across choices',(lg-lg.mean(0)).std().round(2),'| fall sd dates',dd[:,hit].mean(0).std().round(3),'choices',(dd[:,hit]-dd[:,hit].mean(0)).std().round(3))
    era=np.array([a.year for _,_,a in W]); 
    for lo,hi in((1929,1949),(1950,1979),(1980,2016)):
        m=hit&(era>=lo)&(era<=hi); print('  starts',lo,hi,'median money',dict(zip(B,np.median(g[:,m],1).round(2).tolist())),'median fall',dict(zip(B,np.median(dd[:,m],1).round(2).tolist())))
