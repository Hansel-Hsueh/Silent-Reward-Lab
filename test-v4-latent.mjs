import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {engine} from './engine.mjs';import {fresh,save,load,run} from './v4/train.mjs';import {row,FeatureCodec} from './v4/features.mjs';
import {presets,standard,layout2,layoutNew,MODEL2} from './v4/shape.mjs';import {create2,forward2} from './v4/latent.mjs';
import {emptyProgress,logTraining,logValidation,restoreProgress} from './v4/progress.mjs';
const progress=emptyProgress(),rows=Array.from({length:8},(_,i)=>({floor:i,total:i,win:+(i===7)}));
for(let seq=1;seq<=202;seq++){logTraining(progress,seq,rows[0]);logValidation(progress,seq,rows)}
assert.equal(progress.train.length,200);assert.equal(progress.train[0].seq,3);
assert.equal(progress.trainTrace.points.length,2);assert.equal(progress.trainTrace.points[0].start,1);
assert.equal(progress.trainTrace.points[1].end,200);assert.equal(progress.trainTrace.pending.n,2);
assert.equal(progress.validation.length,200);assert.equal(progress.validation[0].seq,3);
assert.equal(logValidation(progress,202,rows).reward,3.5);assert.equal(progress.validation.length,200);
assert.deepEqual(restoreProgress(progress,202),progress);assert.throws(()=>restoreProgress(progress,201));
// Rolling 5,000-episode window keeps at most 50 complete 100-episode buckets.
const longRun=emptyProgress();
for(let seq=1;seq<=5205;seq++)logTraining(longRun,seq,{floor:seq%50,total:seq/100,win:+(seq%100===0)});
assert.equal(longRun.trainTrace.points.length,49);
assert.equal(longRun.trainTrace.points[0].start,301);
assert.equal(longRun.trainTrace.points.at(-1).end,5200);
assert.equal(longRun.trainTrace.pending.start,5201);assert.equal(longRun.trainTrace.pending.n,5);
assert.deepEqual(restoreProgress(longRun,5205),longRun);
// Legacy checkpoints without trainTrace reconstruct buckets from retained train rows.
const {trainTrace:_omit,...legacyProgress}=progress;
const rebuilt=restoreProgress(legacyProgress,202);
assert.equal(rebuilt.trainTrace.points.length,2);
assert.equal(rebuilt.trainTrace.points[0].start,3);assert.equal(rebuilt.trainTrace.pending,null);
const oldProgress={verifyEvery:0,train:[],validation:[]};
assert.deepEqual(restoreProgress(oldProgress,0),{...emptyProgress(),verifyEvery:0});
const configured=restoreProgress({...progress,latestEvery:0,verifyEvery:0,verifyCount:3},202);
assert.throws(()=>logValidation(configured,203,rows));
assert.equal(logValidation(configured,203,rows.slice(0,3)).n,3);
assert.deepEqual(restoreProgress(configured,203),configured);
for(const fields of [{latestEvery:-1},{latestEvery:1.5},{verifyCount:0},{verifyCount:257},{verifyCount:null}]){
  assert.throws(()=>restoreProgress({...progress,...fields},202));
}
const shape={...standard,d:24,h:16,depth:2,branchDepth:2,slots:3,heads:3,branchHeads:4,ff:32};
for(const [preset,n] of [[standard,204769],[presets.compare,270305],[presets.small,67729]])assert.equal(layout2(preset).size,n);
for(const bad of [{heads:5},{branchHeads:3},{depth:0},{e:1},{slots:0},{h:2.5},{extra:0}])assert.throws(()=>layout2({...standard,...bad}));
const heavy={...standard,bins:1024,e:8,d:176,depth:2,ff:96};
assert.ok(layout2(heavy).size<1500000);assert.throws(()=>layoutNew(heavy),/乘加/);
const larger=new FeatureCodec({},4096);
const m=create2(shape),{L,w}=m,feature=Array.from({length:40},(_,i)=>'test:'+i).find(k=>larger.row(k)[0]>=2048);assert.ok(feature);assert.notDeepEqual(row(feature),larger.row(feature));
const x={branch:'management',objects:['p','q','r','s'].map(k=>({base:row(k),role:row('role:'+k)})),actions:[{row:row('a'),refs:[1],target:2},{row:row('b'),refs:[2],target:null}]};
const g=new Float64Array(L.size),f=forward2(m,x,g);f.backward(0,1,.3);assert.ok(g.slice(L.branches[1].bind).every(v=>v===0));
const objective=()=>{const f=forward2(m,x);return Math.log(f.p[0])+.3*f.value};
function fd(p,n){let idx=p;for(let i=p+1;i<p+n;i++)if(Math.abs(g[i])>Math.abs(g[idx]))idx=i;assert.ok(Math.abs(g[idx])>1e-12,`unused ${idx}`);const before=w[idx],eps=.002;w[idx]=before+eps;const hi=objective(),wp=w[idx];w[idx]=before-eps;const lo=objective(),wm=w[idx];w[idx]=before;assert.ok(Math.abs((hi-lo)/(wp-wm)-g[idx])<2e-6,`gradient ${idx}`)}
fd(L.slots,shape.slots*shape.d);for(const b of L.blocks){for(const side of [b.read,b.write])for(const offset of Object.values(side))fd(offset,shape.d**2);fd(b.up,shape.ff*shape.d);fd(b.down,shape.ff*shape.d)}
const H=L.branches[0];for(const [i,b] of H.layers.entries()){fd(b.q,L.h*(i?L.h:L.d));fd(b.kv,L.d*L.h)}fd(H.out,L.h);fd(L.value,L.d);
const modHeads={...m,L:layout2({...shape,heads:1,branchHeads:1})};assert.notDeepEqual(f.p,forward2(modHeads,x).p);const rev=forward2(m,{...x,actions:x.actions.toReversed()});assert.equal(rev.value,f.value);assert.deepEqual(f.p,rev.p.toReversed());
const call=await engine(readFileSync(new URL('./sts-public.wasm',import.meta.url)));for(const opts of [{shape},{d:32}]){const a=fresh({...opts,cap:20,samples:2});run(call,a);const ck=save(a);assert.equal(ck.model===MODEL2,!!opts.shape);const b=load(ck);assert.deepEqual(load({...ck,progress:undefined}).progress,emptyProgress());assert.deepEqual(run(call,a),run(call,b));assert.deepEqual(save(a),save(b));if(opts.shape){assert.deepEqual(ck.shape,shape);assert.throws(()=>load({...ck,shape:{...shape,depth:0}}));assert.throws(()=>load({...ck,shape:undefined}))}}
console.log('PASS: counts, shape validation, vocabulary selection, stacked multi-head forward/backward, configured & legacy exact resume');
