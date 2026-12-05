import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {engine} from './engine.mjs';
import {Frame,logitsBuffer} from './v4/kernel.mjs';
import {simdAvailable,useSIMD,withGradientArena} from './v4/linear-simd.mjs';
import {fresh,rollout} from './v4/train.mjs';
import {presets} from './v4/shape.mjs';

function projection(mode,{count,k,n,alias=false,tanh=false}){
  const w=Float32Array.from({length:k*n+2*n+1},(_,i)=>.6*Math.cos(i*.153));
  const f=new Frame(mode==='simd');
  f.reset(w,true);
  const input=f.vector(count*(k+1));
  for(let i=0;i<count*(k+1);i++)f.v[input+i]=i%12?Math.sin(i*.306):i%24?0:-0;
  const xs=f.list(count);
  // Non-contiguous inputs test gather/scatter. Alias a proper sub-vector in one case.
  for(let i=0;i<count;i++)f.refs[xs+i]=i*(k+1);
  if(alias)f.refs[xs+2]=f.refs[xs+1]+2;
  let projected;
  if(mode==='scalar'){
    projected=f.list(count);
    for(let i=0;i<count;i++)f.refs[projected+i]=f.linear(f.refs[xs+i],0,k,n);
    if(tanh)for(let i=0;i<count;i++)f.refs[projected+i]=f.one(f.refs[projected+i],n);
  }else projected=f.linearBatch(xs,count,0,k,n,tanh);
  const ys=mode==='scalar'?f.list(count):f.pairBatch(projected,projected,count,n);
  if(mode==='scalar')for(let i=0;i<count;i++){
    const y=f.pair(f.refs[projected+i],f.refs[projected+i],n);f.refs[ys+i]=y;
  }
  logitsBuffer(f,count);
  for(let i=0;i<count;i++)f.logits[i]=f.linear(f.refs[ys+i],k*n,n,1);
  // A later consumer seeds input gradients before the projection reverses.
  const value=f.linear(f.refs[xs+1],k*n+n,Math.min(k,n),1);
  f.output(count,value,w.length-1);
  const target=Float64Array.from(w,(v,i)=>(i%23?v:0)/3);
  f.reverse(target,count-1,1.7,-.4);
  return {p:f.probs,value:f.value,dW:target,dx:f.grad.slice(input,input+count*(k+1)),used:f.used,ops:f.ops};
}
function bytes(v){return new Uint8Array(v.buffer,v.byteOffset,v.byteLength)}
for(const dims of [
  {count:9,k:33,n:87},{count:11,k:41,n:61,tanh:true},{count:8,k:33,n:87,tanh:true,alias:true},
  {count:8,k:32,n:32},{count:9,k:40,n:41,tanh:true},{count:11,k:24,n:49,alias:true},
  {count:1,k:17,n:9,tanh:true},{count:7,k:96,n:1}
]){
  const ref=projection('scalar',dims);
  for(const mode of ['js','simd']){
    const got=projection(mode,dims);
    assert.equal(got.value,ref.value);
    for(const key of ['p','dW','dx'])assert.deepEqual(bytes(got[key]),bytes(ref[key]),mode+' '+key);
    assert.ok(got.ops<=ref.ops);
    if(dims.tanh)assert.ok(got.used<ref.used);
  }
}
assert.equal(useSIMD(9,33,87),simdAvailable);

// Scoped dW write-back must not leak partial results after an exception or
// reuse the snapshot when the same weight array changes between episodes.
if(simdAvailable){
  const w=new Float32Array(33).fill(.25),target=new Float64Array(33).fill(.5);
  const before=target.slice();
  assert.throws(()=>withGradientArena(true,w,target,arena=>{
    arena.prepare({v:new Float64Array(3),used:3,refs:new Int32Array(0),refsUsed:0});
    arena.dw.fill(42);
    assert.equal(withGradientArena(true,w,target,inner=>inner),null);
    throw Error('stop this episode');
  }),/stop this episode/);
  assert.deepEqual(target,before);
  w.fill(-.75);
  withGradientArena(true,w,target,arena=>{
    arena.prepare({v:new Float64Array(16384),used:16384,refs:new Int32Array(4),refsUsed:4});
    assert.deepEqual(arena.w,w);assert.deepEqual(arena.dw,before);arena.dw[3]+=1;
  });
  before[3]+=1;assert.deepEqual(target,before);
}

const call=await engine(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
const state=fresh({shape:presets.small,ascension:0,cap:72});
function trial(opts){
  let starts=0,steps=0;
  const counted=cmd=>{
    if(cmd.cmd==='new_run')starts++;
    if(cmd.cmd==='step')steps++;
    return call(cmd);
  };
  const gradient=new Float64Array(state.model.w.length);
  const dirty=new Uint8Array(state.model.L.shape.bins);
  const {frameSteps,obsSteps,replaySteps,reforwardMs,retainedBytes,engineMs,rolloutMs,...row}=rollout(
    counted,state.model,state.settings,1,{train:true,gradient,dirty,measure:true,record:true,...opts}
  );
  return {row,gradient,dirty,starts,steps,frameSteps,obsSteps,replaySteps};
}
const ref=trial({frameBytes:0,obsBytes:0,cache:false,simd:false});
assert.equal(ref.replaySteps,ref.row.steps);
assert.equal(ref.starts,2);
const frames=trial({}),obs=trial({frameBytes:0}),mixed=trial({frameBytes:512*1024,obsBytes:80*1024});
assert.equal(frames.starts,1);assert.ok(frames.frameSteps>0);
assert.equal(obs.starts,1);assert.equal(obs.obsSteps,ref.row.steps);assert.equal(obs.frameSteps,0);
assert.equal(mixed.starts,2);assert.ok(mixed.frameSteps>0&&mixed.obsSteps>0&&mixed.replaySteps>0);
for(const result of [frames,obs,mixed]){
  assert.equal(result.steps,result.starts*result.row.steps);
  assert.equal(result.frameSteps+result.obsSteps+result.replaySteps,result.row.steps);
  assert.equal(result.row.steps,result.row.samples);
  assert.deepEqual(result.row,ref.row);
  assert.deepEqual(bytes(result.gradient),bytes(ref.gradient));
  assert.deepEqual(result.dirty,ref.dirty);
}
console.log('PASS: scalar / blocked JS / WASM projection parity, fused tape size, exact full-step retention tiers');
