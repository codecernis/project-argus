import sqlite3,time,os,signal,multiprocessing as mp,numpy as np,pandas as pd,io,sys
DB='t.db'
def con():
    c=sqlite3.connect(DB,timeout=60); c.execute('pragma journal_mode=wal'); c.execute('pragma synchronous=full'); c.execute('pragma foreign_keys=on'); return c
SCHEMA='''
create table fetch(id integer primary key, ticker text not null, at text not null, note text);
create table price(ticker text not null, day text not null, fetch integer not null references fetch(id), gone integer not null default 0,
 open real, high real, low real, close real, volume real, dividends real, splits real, primary key(ticker,day,fetch)) without rowid;
create trigger price_fixed before update on price begin select raise(abort,'append only'); end;
create trigger price_kept before delete on price begin select raise(abort,'append only'); end;'''
C=['open','high','low','close','volume','dividends','splits']
READ='''select day,open,high,low,close,volume,dividends,splits from price p where ticker=? and fetch=(select max(fetch) from price q where q.ticker=p.ticker and q.day=p.day and q.fetch<=?) and gone=0 order by day'''
def frame(seed,n=6300):
    r=np.random.default_rng(seed); c=100*np.exp(np.cumsum(r.normal(.0003,.015,n)))
    a=np.column_stack([c*np.exp(r.normal(0,.004,n)) for _ in range(3)]+[c,r.integers(1e5,1e8,n).astype(float),np.zeros(n),np.zeros(n)])
    return pd.DataFrame(a,index=pd.bdate_range('2002-01-01',periods=n).strftime('%Y-%m-%d'),columns=C)
def read(c,t,upto=1<<60):
    got=c.execute(READ,(t,upto)).fetchall(); return pd.DataFrame([r[1:] for r in got],index=[r[0] for r in got],columns=C)
def save(c,t,new,at='x',die=False):
    c.execute('begin immediate'); old=read(c,t)
    f=c.execute('insert into fetch(ticker,at) values(?,?)',(t,at)).lastrowid
    both=old.reindex(new.index); diff=~((both==new)|(both.isna()&new.isna()&new.index.isin(old.index)[:,None])).all(axis=1)
    rows=[(t,d,f,0,*map(float,v)) for d,v in zip(new.index[diff],new[diff].to_numpy())]
    rows+=[(t,d,f,1,*[None]*7) for d in old.index.difference(new.index)]
    for i,r in enumerate(rows):
        c.execute('insert into price values(?,?,?,?,?,?,?,?,?,?,?)',r)
        if die and i==len(rows)//2: os.kill(os.getpid(),signal.SIGKILL)
    c.commit(); return f,len(rows)
def dier(): save(con(),'KILL',frame(7),die=True)
def writer(k):
    c=con()
    for i in range(25): save(c,f'W{(k+i)%5}',frame(k*100+i,300))
if __name__=='__main__':
    for x in (DB,DB+'-wal',DB+'-shm'):
        if os.path.exists(x): os.remove(x)
    c=con(); c.executescript(SCHEMA); t=time.time()
    for i in range(200): save(c,f'T{i}',frame(i))
    print('save 200x25y',round(time.time()-t,1),'s'); c.execute('pragma wal_checkpoint(truncate)'); print('size MB',os.path.getsize(DB)/1e6)
    t=time.time(); 
    for i in range(200): x=read(c,f'T{i}')
    print('read one ms',(time.time()-t)*5)
    a=frame(5); print('exact',(read(c,'T5')==a).all().all()); buf=io.StringIO(); a.to_csv(buf); buf.seek(0); t=time.time(); b=pd.read_csv(buf,index_col=0); print('csv ms',(time.time()-t)*1000,'csv exact',(b==a).all().all())
    f1=c.execute("select max(id) from fetch").fetchone()[0]
    n=a.copy(); n.iloc[100,3]*=1.01; n=n.drop(n.index[50]); print('revision rows written',save(c,'T5',n)[1],'latest ok',(read(c,'T5')==n).all().all(),'old version ok',read(c,'T5',f1).equals(read(c,'T5',f1)) and (read(c,'T5',f1)==a).all().all())
    print('same again writes',save(c,'T5',n)[1])
    split=n.copy(); split[C[:4]]/=2; print('split rewrite rows',save(c,'T5',split)[1])
    for q in ("update price set close=1 where ticker='T5'","delete from price where ticker='T5'"):
        try: c.execute(q); print('ALLOWED',q)
        except sqlite3.IntegrityError as e: print('refused',e)
    c.rollback()
    p=mp.Process(target=dier); p.start(); p.join(); c=con(); print('killed mid-save, exit',p.exitcode,'rows left',len(read(c,'KILL')),'fetches',c.execute("select count(*) from fetch where ticker='KILL'").fetchone()[0])
    t=time.time(); ps=[mp.Process(target=writer,args=(k,)) for k in range(4)]; [p.start() for p in ps]; [p.join() for p in ps]
    print('4 writers x25 exits',[p.exitcode for p in ps],'fetches',c.execute("select count(*) from fetch where ticker like 'W%'").fetchone()[0],round(time.time()-t,1),'s',c.execute('pragma integrity_check').fetchone())
    d=sqlite3.connect('backup.db'); t=time.time(); c.backup(d); print('backup s',round(time.time()-t,2)); print(sqlite3.sqlite_version)
