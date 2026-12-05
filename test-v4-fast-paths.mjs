import assert from 'node:assert/strict';
import {Frame,FrozenCache} from './v4/kernel.mjs';
import {create,forwardLegacyFrame} from './v4/model.mjs';
import {create2,forwardLatentFrame} from './v4/latent.mjs';
import {presets} from './v4/shape.mjs';
import {simdAvailable,withGradientArena,forwardSIMD} from './v4/linear-simd.mjs';

const bytes=v=>new Uint8Array(v.buffer,v.byteOffset,v.byteLength);
const same=(a,b)=>assert.deepEqual(bytes(a),bytes(b));
const route={row:[2,.5,3,.7],walk:[],fly:[]};
const objects=Array.from({length:17},(_,i)=>({base:[i,.42,20+i,-.13],role:[50+i,.3],
  ...(i===1?{route:{row:[1,.3],walk:[route],fly:[route]}}:{})}));
const action={row:[201,.7,202,-.1],refs:[1,2],target:3};
const deep={...presets.small,depth:2,branchDepth:2};
for(const [model,forward] of [[create(32),forwardLegacyFrame],[create2(deep),forwardLatentFrame]]){
  for(const branch of ['combat','management'])for(const count of [1,2]){
    const x={branch,objects,actions:count===1?[action]:[action,{row:[204,.7],refs:[],target:null}]};
    function run(prune,simd){
      const frame=new Frame(simd),gradient=Float64Array.from(model.w,(_,i)=>i%37/29);
      const dirty=new Uint8Array(model.L.shape?.bins??2048),cache=new FrozenCache();
      withGradientArena(simd,model.w,gradient,arena=>{
        frame.forwardArena=arena;
        // Populate the frozen caches before recording, as in an actual rollout.
        forward(model,x,frame,false,cache,prune);
        forward(model,x,frame,true,cache,prune);frame.reverse(gradient,0,-2.4,.7,dirty,arena);
      });
      return {value:frame.value,p:frame.probs,used:frame.used,gradient,dirty};
    }
    const ref=run(false,false);
    for(const mode of [false,true]){
      const fast=run(true,mode);
      assert.equal(fast.value,ref.value);same(fast.p,ref.p);same(fast.gradient,ref.gradient);same(fast.dirty,ref.dirty);
      assert.equal(fast.dirty[201],1);assert.ok(count===1?fast.used<ref.used:fast.used===ref.used);
    }
  }
}

if(simdAvailable){
  const w=Float32Array.from({length:2*512*512+32},(_,i)=>Math.cos(i*.43));
  const target=new Float64Array(w.length);
  function check(arena,p,k,n,count){
    const used=count*(k+2),v=new Float64Array(used+count*n),refs=new Int32Array(count);
    for(let i=0;i<used;i++)v[i]=Math.sin(i*.17);
    for(let i=0;i<count;i++)refs[i]=(count-1-i)*(k+2);
    const expected=new Float64Array(count*n);
    for(let i=0;i<count;i++)for(let j=0;j<n;j++)for(let t=0;t<k;t++)expected[i*n+j]+=w[p+j*k+t]*v[refs[i]+t];
    forwardSIMD(v,w,refs,0,count,p,k,n,used,arena);
    same(v.subarray(used),expected);
  }
  for(let run=0;run<2;run++){
    w[32]+=1; // the second scope must repack the same backing store
    withGradientArena(true,w,target,arena=>{
      for(const count of [1,2,3,8,11])check(arena,32,32,40,count);
      const at=arena.panel(32,32,40);assert.ok(at);assert.equal(arena.panel(32,32,40),at);
      assert.equal(arena.panel(32,40,32),0);check(arena,32,40,32,3); // conflicting layout fallback
      assert.equal(arena.panel(4096,32,41),0);check(arena,4096,32,41,7);
      assert.equal(arena.panel(0,512,512),0);check(arena,0,512,512,1); // cap, no eviction of the first panel
      assert.equal(arena.panel(32,32,40),at);
    });
  }
}
console.log('PASS: frozen panel reuse / bounds / mutation; forced-step value, gradient and sparse mask parity');
