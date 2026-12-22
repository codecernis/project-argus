const P='/Users/kyle-osx/developer/project/argus-brainstorm/spike/';require(P+'engine.js');const E=Engine,d=require(P+'data.json');E.load(d);
const pc=x=>(100*x).toFixed(0)+'%';
// habits: act only at pauses, using only what's known then
const habits={never:()=>null,cashAtFall:(r,w)=>w==='pause'?{cash:1}:null,
 lockThenGamble:(r,w)=>{const v=E.total(r.pots);if(v>=r.need.amount)return{cash:1};return (r.day-r.start)>=(r.end-r.start)/2-1?{double:1}:null}};
for(const [nm,plan] of [['60/40',{mix:1}],['30/70',{cautious:1}],['hold',{hold:1}]])for(const n of E.NEEDS)for(const [h,f] of Object.entries(habits)){
 const st=E.starts(n.years);let met=0,kept=0,far=0;const era=[[0,0],[0,0],[0,0]];
 for(const s of st){const r=E.begin(s,plan,.3,n);let w;while((w=E.advance(r))!=='end'){if(w==='quarter')continue;const p=f(r,w);if(p&&JSON.stringify(p)!==JSON.stringify(r.changes.at(-1)?.plan))E.change(r,p,'');}
  const j=E.judge(r.path,.3,n.amount);met+=j.met;kept+=j.kept;far+=j.money<.8*n.amount;const e=d.dates[s]<'1980'?0:d.dates[s]<'2000'?1:2;era[e][0]+=j.met;era[e][1]++;}
 console.log(nm.padEnd(6),n.id.padEnd(11),h.padEnd(15),'reached',pc(met/st.length),'kept30',pc(kept/st.length),'>20% short',pc(far/st.length),'eras',era.map(e=>pc(e[0]/e[1])).join(' '));}
// the 1977 run
const uni=E.NEEDS[2],s=d.dates.indexOf('1977-04-01'),p0={trend:.3,steady:.35,double:.35};
const run=(sw,plan)=>{const r=E.begin(s,p0,.3,uni);let w,log=[];while((w=E.advance(r))!=='end'){if(w!=='quarter')log.push([w,d.dates[r.day],Math.round(E.total(r.pots))]);if(sw&&w==='there')E.change(r,plan,'');}return{r,log}};
const a=run(true,{cautious:1});console.log(JSON.stringify(a.log),a.r.path.at(-1).toFixed(2));
const i=d.dates.indexOf('1985-04-25'),ask={amount:125000,money:125530,days:a.r.end-i};
for(const [k,p] of [['keep',p0],['30/70',{cautious:1}],['cash',{cash:1}]]){const o=E.outlook(p,ask);console.log(k,pc(o.reach),Math.round(o.least));}
// a year on
const on=(m,pl)=>{const e=a.r.end,to=d.dates.findIndex(x=>x>'1988-04-01')-1;let pots=Object.fromEntries(Object.entries(pl).map(([k,x])=>[k,m*x])),lo=1e9;for(let q=e+1;q<=to;q++){let v=0;for(const k in pots){pots[k]*=1+(k==='cash'?d.cash[q]:d.ret[k][q]);v+=pots[k];}lo=Math.min(lo,v)}return[Math.round(E.total(pots)),Math.round(lo)]};
console.log('year on: 30/70',on(195123,{cautious:1}),'cash',on(195123,{cash:1}));
const u=E.begin(s,p0,.3,uni);while(E.advance(u)!=='end');const e=a.r.end,to=d.dates.findIndex(x=>x>'1988-04-01')-1;let v=0;for(const k of ['trend','steady','double']){let g=u.pots[k];for(let q=e+1;q<=to;q++)g*=1+d.ret[k][q];v+=g}console.log('untouched',Math.round(E.total(u.pots)),'->',Math.round(v));
// falls
let pk=0,at=0,lo=0,la=0,v2=1;const out=[];d.ret.hold.forEach((x,q)=>{v2*=1+x;if(v2>pk){if(lo<=-.15)out.push(d.dates[at]+'>'+d.dates[la]+' '+pc(lo));pk=v2;at=q;lo=0}else if(v2/pk-1<lo){lo=v2/pk-1;la=q}});if(lo<=-.15)out.push('open '+d.dates[at]+'>'+d.dates[la]+' '+pc(lo));console.log(out.length,out.join(' | '));
