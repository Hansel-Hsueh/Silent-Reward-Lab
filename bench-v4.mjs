// Real WASM, fixed seeds and weights; no checkpoint writes.
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {availableParallelism} from 'node:os';
import {engine} from './engine.mjs';
import {EpisodePool} from './episode-pool.mjs';
import {WorkerAdapter} from './worker-node.mjs';
import {batchSize,workerCount} from './batching.mjs';
import {presets,estimateStep} from './v4/shape.mjs';
import {commit,fresh,run} from './v4/train.mjs';
import {play} from './v4/batch.mjs';
import {simdAvailable} from './v4/linear-simd.mjs';

const [preset='standard',countText='18',capText='220',workerText='1',batchText='1',samplesText='0',kernel='auto']=process.argv.slice(2);
const count=Number(countText),cap=Number(capText),widths=workerText.split(',').map(n=>workerCount(+n));
const batch=batchSize(+batchText);
const simd=kernel!=='js';
if((!Object.hasOwn(presets,preset)&&preset!=='legacy')||!Number.isInteger(count)||count<1||!['auto','js'].includes(kernel)){
  throw Error('node bench-v4.mjs [standard|compare|small|legacy] [局数] [步数上限] [路数,路数] [批大小] [每局反传步数：0 全步，1–128 抽样] [auto|js]');
}
const settings={ascension:0,cap,minibatch:batch,samples:Number(samplesText),...(preset==='legacy'?{d:64}:{shape:presets[preset]})};
const module=await WebAssembly.compile(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
const call=await engine(module);
const pool=new EpisodePool(()=>new WorkerAdapter(new URL('./rollout-worker.mjs',import.meta.url)));
function digest(state){
  const hash=createHash('sha256');
  for(const vec of [state.model.w,state.opt.m,state.opt.v])hash.update(Buffer.from(vec.buffer));
  return hash.digest('hex').slice(0,24);
}
async function advance(state,n,workers,measure=false){
  if(batch===1)return [run(call,state,{measure,simd})];
  const data=await play(call,module,pool,state,'train',n,workers,measure,{simd});
  commit(state,data.rows,data.gradient);return data.rows;
}
try{
  for(const workers of widths){
    pool.trim(workers);
    const warm=fresh(settings);
    for(let i=0;i<(batch===1?3:2);i++)await advance(warm,batch,workers);
    const state=fresh(settings);let steps=0,engineMs=0,rolloutMs=0,frameSteps=0,obsSteps=0,replaySteps=0;
    const start=performance.now();
    for(let i=0;i<count;i+=batch){
      const rows=await advance(state,Math.min(batch,count-i),workers,true);
      for(const r of rows){
        steps+=r.steps;engineMs+=r.engineMs;rolloutMs+=r.rolloutMs;
        frameSteps+=r.frameSteps??0;obsSteps+=r.obsSteps??0;replaySteps+=r.replaySteps??0;
      }
    }
    const ms=performance.now()-start;
    console.log(JSON.stringify({preset,count,cap,node:process.version,cores:availableParallelism(),
      workers:Math.min(workers,batch),batch,samples:settings.samples,kernel:simd&&simdAvailable&&preset!=='legacy'?'simd':'js',
      steps,ms:Math.round(ms),stepsPerSecond:Math.round(steps*1000/ms),
      ...(settings.samples===0?{frameSteps,obsSteps,replaySteps}:{}),
      engineMs:Math.round(engineMs),rolloutMs:Math.round(rolloutMs),
      enginePercent:+(100*engineMs/rolloutMs).toFixed(1),referenceFMA:settings.shape&&estimateStep(settings.shape),
      updates:state.opt.t,digest:digest(state)}));
  }
}finally{pool.trim(0)}
