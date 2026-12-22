from common import *
for inc in(False,True):
    c,r,div,rf=load(inc); st=streams(c,r,div,rf); W=windows(c.index); D={k:maxdd(mat(st[k],W)) for k in st}; H=D['hold']
    print('\nINCOME' if inc else 'PRICE ONLY','hold annual since 1929',round((np.prod(1+st['hold'][260:])**(365.25/(c.index[-1]-c.index[260]).days)-1)*100,1),'>20',(H[0]<-.2).mean().round(3),'>30',(H[0]<-.3).mean().round(3),'median money',np.median(H[1]).round(2),'lost money',(H[1]<1).mean().round(3))
    for k in('ma','mom','vol','mix3'):
        b=signals(c,r)[k].iloc[258:].mean() if k!='mix3' else np.mean([signals(c,r)[q].iloc[258:].mean() for q in('ma','mom','vol')]); d,g=maxdd(mat(b*(r+div)+(1-b)*rf,W))
        print(k,'money>hold',(D[k][1]>H[1]).mean().round(3),'fall<hold',(D[k][0]>H[0]).mean().round(3),'median money',np.median(D[k][1]).round(2),'| v const mix: money',(D[k][1]>g).mean().round(3),'fall',(D[k][0]>d).mean().round(3))
    if inc:
        tr=px('^SP500TR'); a=st['hold'][c.index.searchsorted(tr.index[0])+1:]; print('check since 1988: rough x',np.prod(1+a).round(1),'actual total return x',round(tr.iloc[-1]/tr.iloc[0],1))
