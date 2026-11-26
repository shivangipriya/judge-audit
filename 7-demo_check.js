const fs=require('fs');const h=fs.readFileSync(__dirname+'/../demo.html','utf8');
const js=h.split('<script>')[1].split('</script>')[0];
const vm=require('vm');const ctx={document:undefined,console,Math};vm.createContext(ctx);
vm.runInContext(js+';this.api={perQ,pooled,ci,st,D}',ctx);
const R=JSON.parse(fs.readFileSync(__dirname+'/../results.json','utf8'));const a=ctx.api;let bad=0,n=0;
for(const s of['S1','S2'])for(const [kind,k] of[['gh','gpt_human'],['hh','human_human']])for(const [t,lab] of[[0,'pooled'],[1,'turn1'],[2,'turn2']]){
  const p=a.pooled(a.perQ(kind,{setup:s,turn:t,cat:-1,pair:-1}));const e=R[s][k+'_'+lab];n++;
  if(p.n!==e.n_vote_pairs||Math.abs(p.est-e.estimate)>1e-12){bad++;console.log('MISMATCH',s,k,lab,p,e)}
}
console.log('cells',n,'mismatch',bad);
// slices sum to whole
let sum=0;for(let c=0;c<8;c++)sum+=a.pooled(a.perQ('gh',{setup:'S1',turn:0,cat:c,pair:-1})).n;
console.log('cat sum',sum,'whole',a.pooled(a.perQ('gh',{setup:'S1',turn:0,cat:-1,pair:-1})).n);
sum=0;for(let c=0;c<15;c++)sum+=a.pooled(a.perQ('hh',{setup:'S2',turn:0,cat:-1,pair:c})).n;
console.log('pair sum',sum,'whole',a.pooled(a.perQ('hh',{setup:'S2',turn:0,cat:-1,pair:-1})).n);
const c=a.ci(a.perQ('gh',{setup:'S2',turn:0,cat:-1,pair:-1}));console.log('ci',c, 'python',R.S2.gpt_human_pooled.ci_question_bootstrap);
console.log('cases',a.D.cases.length);
