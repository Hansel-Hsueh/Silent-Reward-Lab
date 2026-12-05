// Paired full training measurements from two local checkouts. No checkpoint IO.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile} from 'node:fs/promises';
import {resolve,sep} from 'node:path';
import {pathToFileURL} from 'node:url';

const [baseline,widthText='1,4,8',roundText='3',samplesText='0']=process.argv.slice(2);
const widths=widthText.split(',').map(Number),rounds=Number(roundText),samples=Number(samplesText);
if(!baseline||widths.some(n=>!Number.isInteger(n)||n<1||n>8)||!Number.isInteger(rounds)||rounds<1||rounds>20||
  !Number.isInteger(samples)||samples<0||samples>128){
  throw Error('node bench-v4-compare.mjs <baseline checkout> [workers: 1,4,8] [rounds: 1–20] [samples: 0–128]');
}
const batch=8,cap=160,batches=2;
const median=a=>{const s=[...a].sort((a,b)=>a-b),i=s.length>>1;return s.length%2?s[i]:(s[i-1]+s[i])/2};
function digest(state){
  const hash=createHash('sha256');
  for(const a of [state.model.w,state.opt.m,state.opt.v])hash.update(a);
  return hash.digest('hex').slice(0,24);
}
async function implementation(root){
  const at=file=>new URL(file,root);
  const [{engine},{EpisodePool},{WorkerAdapter},{fresh,commit},{play},{standard}]=await Promise.all(
    ['engine','episode-pool','worker-node','v4/train','v4/batch','v4/shape'].map(p=>import(at(p+'.mjs'))));
  const module=await WebAssembly.compile(await readFile(at('sts-public.wasm'))),call=await engine(module);
  const pool=new EpisodePool(()=>new WorkerAdapter(at('rollout-worker.mjs')));
  return {
    fresh:()=>fresh({shape:standard,ascension:0,cap,minibatch:batch,samples}),
    async advance(state,width){
      const start=performance.now();
      const data=await play(call,module,pool,state,'train',batch,width);
      commit(state,data.rows,data.gradient);
      return {ms:performance.now()-start,steps:data.rows.reduce((n,r)=>n+r.steps,0)};
    },
    close:()=>pool.trim(0)
  };
}
const impl=await Promise.all([implementation(pathToFileURL(resolve(baseline)+sep)),implementation(new URL('.',import.meta.url))]);
try{
  for(const workers of widths){
    const rates=[[],[]],speedups=[];let endpoint,steps;
    for(let round=-1;round<rounds;round++){
      const states=impl.map(m=>m.fresh()),times=[0,0],counts=[0,0];
      for(let b=0;b<batches;b++){
        // AB/BA at batch granularity to reduce drift from turbo/thermal load.
        for(const i of ((round+b)&1?[1,0]:[0,1])){
          const r=await impl[i].advance(states[i],workers);
          times[i]+=r.ms;counts[i]+=r.steps;
        }
      }
      assert.equal(counts[0],counts[1]);assert.equal(states[0].opt.t,states[1].opt.t);
      endpoint=digest(states[0]);assert.equal(digest(states[1]),endpoint);
      steps=counts[0];
      if(round>=0){
        for(let i=0;i<2;i++)rates[i].push(Math.round(steps*1000/times[i]));
        speedups.push(times[0]/times[1]);
      }
    }
    console.log(JSON.stringify({workers,samples,batch,cap,steps,rounds,digest:endpoint,
      baseline:rates[0],current:rates[1],medianStepsPerSecond:rates.map(median),pairedSpeedup:+median(speedups).toFixed(3)}));
    for(const m of impl)m.close();
  }
}finally{for(const m of impl)m.close()}
