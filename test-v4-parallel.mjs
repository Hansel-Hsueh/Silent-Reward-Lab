// In-memory comparisons with real WASM. No user checkpoint writes.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {engine} from './engine.mjs';
import {EpisodePool} from './episode-pool.mjs';
import {WorkerAdapter} from './worker-node.mjs';
import {fresh,load,run,save,commit} from './v4/train.mjs';
import {boundarySize,play} from './v4/batch.mjs';
import {presets} from './v4/shape.mjs';

const module=await WebAssembly.compile(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
const call=await engine(module),pool=new EpisodePool(()=>new WorkerAdapter(new URL('./rollout-worker.mjs',import.meta.url)));
const options={shape:presets.small,ascension:0,cap:75,minibatch:4};
try{
  const serial=fresh(options),parallel=load(save(serial));
  for(let i=0;i<3;i++){
    const a=await play(call,module,pool,serial,'train',4,1);
    const b=await play(call,module,pool,parallel,'train',4,2);
    assert.deepEqual(a.rows,b.rows);
    assert.deepEqual(a.gradient,b.gradient);
    commit(serial,a.rows,a.gradient);commit(parallel,b.rows,b.gradient);
    assert.deepEqual(save(serial),save(parallel));
  }
  assert.equal(serial.seq,12);assert.equal(serial.opt.t,3);
  const snapshot=save(serial),restored=load(snapshot);
  assert.equal(restored.settings.minibatch,4);assert.equal(restored.opt.t,3);
  assert.throws(()=>load({...snapshot,updates:null}));
  assert.throws(()=>load({...snapshot,adam:{...snapshot.adam,t:serial.seq}}));
  restored.progress.verifyCount=3;
  const evaluationSnapshot=save(restored);
  const a=await play(call,module,pool,restored,'eval',restored.progress.verifyCount,1);
  const b=await play(call,module,pool,restored,'eval',restored.progress.verifyCount,3);
  assert.deepEqual(a.rows.map(row=>row.seed),[800000,800002,800004]);
  assert.deepEqual(a.rows,b.rows);assert.deepEqual(save(restored),evaluationSnapshot);
  restored.seq=498;assert.equal(boundarySize(restored),2);
  restored.progress.verifyEvery=3;assert.equal(boundarySize(restored),2);
  restored.seq=497;assert.equal(boundarySize(restored),1);
  restored.progress.verifyEvery=0;restored.progress.latestEvery=7;
  assert.equal(boundarySize(restored),4);
  restored.seq=502;assert.equal(boundarySize(restored),2);
  restored.progress.latestEvery=0;assert.equal(boundarySize(restored),4);
  restored.progress.verifyEvery=3;assert.equal(boundarySize(restored),2);
}finally{pool.trim(0)}

// The original reservoir is an independent all-step gradient oracle when its limit
// covers the entire episode. Forced single-choice steps must still train the critic.
for(const shape of [{shape:presets.small},{d:32}]){
  const full=fresh({...shape,ascension:0,cap:48}),sampled=load(save(full));
  assert.equal(full.settings.samples,0);
  sampled.settings.samples=128;
  const a=run(call,full),b=run(call,sampled);
  assert.deepEqual(a,b);
  assert.equal(a.samples,a.steps);
  assert.deepEqual(full.model.w,sampled.model.w);
  assert.deepEqual(full.opt,sampled.opt);
  sampled.settings.samples=2;
  assert.equal(run(call,sampled).samples,2);
  assert.equal(run(call,full,{train:false}).samples,0);
  const old=save(full);delete old.settings.samples;
  assert.equal(load(old).settings.samples,32);
  for(const invalid of [-1,129,2.5,null])assert.throws(()=>load({...old,settings:{...old.settings,samples:invalid}}));
}

// Different caching/arena budgets and a deterministic reload cannot change numerics.
for(const settings of [options,{...options,samples:32},{d:64,ascension:0,cap:120,samples:32}]){
  const cached=fresh(settings),plain=load(save(cached));
  for(let i=0;i<4;i++){
    assert.deepEqual(run(call,cached),run(call,plain,{cache:false,retain:false}));
    assert.deepEqual(save(cached),save(plain));
  }
  // Exercise the path even when a randomly initialized policy never spends its energy.
  const forced=cmd=>{
    const view=call(cmd);
    return cmd.cmd==='new_run'?{...view,legal:view.legal.slice(0,1)}:view;
  };
  const withoutLog=run(forced,cached,{train:false});
  const withLog=run(forced,cached,{train:false,record:true});
  assert.ok(withLog.log.some(x=>x.choices===1));
  assert.deepEqual(withoutLog,{...withLog,log:[]});
}
console.log('PASS v4 fixed-order sparse reduction, Worker parity, bounded arena, observation skip & batched resume');
