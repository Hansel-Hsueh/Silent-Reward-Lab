import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {engine} from './engine.mjs';
import {play} from './v4/batch.mjs';
import {fresh,rollout} from './v4/train.mjs';
import {hostPoolMiB,laneBudgets,MiB} from './v4/frame-budget.mjs';

for(const mib of [0,48,96,192,384,768])for(const workers of [1,2,4,8,16]){
  const {local,child}=laneBudgets(mib,workers);
  assert.ok(local+workers*child<=mib*MiB);
  assert.ok(child<=96*MiB&&local<=96*MiB);
}
assert.equal(laneBudgets(768,8).child,93*MiB);
assert.equal(laneBudgets(192,1).local,24*MiB);
assert.throws(()=>laneBudgets(Infinity,8));

const s=fresh({ascension:0,cap:160,minibatch:8}),call=await engine(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
const check=frameBytes=>{
  const gradient=new Float64Array(s.model.w.length);
  const row=rollout(call,s.model,s.settings,3,{train:true,gradient,measure:true,frameBytes});
  return {row,gradient};
};
const a=check(24*MiB),b=check(93*MiB);
for(const k of ['steps','total','samples','stop','seed'])assert.deepEqual(a.row[k],b.row[k]);
assert.deepEqual(new Uint8Array(a.gradient.buffer),new Uint8Array(b.gradient.buffer));
assert.ok(b.row.frameSteps>a.row.frameSteps&&b.row.obsSteps<a.row.obsSteps);
assert.ok(a.row.retainedBytes<=24*MiB&&b.row.retainedBytes<=93*MiB);

assert.equal(await hostPoolMiB(),192); // non-browser
const origFetch=globalThis.fetch,origTime=globalThis.performance,origLocation=globalThis.location;
let now=0,hint=768,calls=0,retired=0;
try{
  globalThis.location={protocol:'http:'};
  globalThis.performance={now:()=>now};
  globalThis.fetch=async()=>{
    calls++;return {ok:true,json:async()=>({poolMiB:hint})};
  };
  const pool={run(_module,job){return job.options.frameBytes},trim(n){assert.equal(n,0);retired++}};
  const size=count=>play(call,null,pool,s,'train',count,8);
  assert.equal(await size(8),93*MiB);
  assert.equal(await size(2),93*MiB); // short batch does not multiply the allowance
  assert.equal(calls,1);
  now+=31_000;hint=96;
  assert.equal(await size(8),laneBudgets(96,8).child);assert.equal(retired,1);
  now+=31_000;hint=9999;assert.equal(await hostPoolMiB(),192);
  now+=31_000;globalThis.fetch=async()=>{throw Error('offline')};assert.equal(await hostPoolMiB(),192);
}finally{
  globalThis.fetch=origFetch;globalThis.performance=origTime;
  if(origLocation===undefined)delete globalThis.location;else globalThis.location=origLocation;
}
console.log('PASS: bounded full-episode frame retention, byte-identical gradients, memory hint / pressure fallback');
