import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {engine} from './engine.mjs';

const module=await WebAssembly.compile(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
const fast=await engine(module),full=await engine(module,{compact:false});
const enc=new TextEncoder(),dec=new TextDecoder();
let compactBytes=0,fullBytes=0;
async function makeWire(){
  const e=(await WebAssembly.instantiate(module)).exports;
  assert.equal(e.public_delta_v1(),1);
  return function call(cmd){
    const b=enc.encode(JSON.stringify(cmd)),p=e.alloc(b.length);
    new Uint8Array(e.memory.buffer,p,b.length).set(b);
    const n=call.bytes=e.call(p,b.length);
    e.dealloc(p,b.length);
    return JSON.parse(dec.decode(new Uint8Array(e.memory.buffer,e.out_ptr(),n)));
  };
}
const wire=await makeWire(),fullWire=await makeWire();

let legacy;
if(process.argv[2])legacy=readFileSync(process.argv[2]);
else try{
  legacy=execFileSync('git',['show','b382a0f:sts-public.wasm'],{
    cwd:fileURLToPath(new URL('.',import.meta.url)),maxBuffer:8*1024*1024,stdio:['ignore','pipe','pipe']
  });
}catch{console.warn('b382a0f not available; pass its WASM file to test legacy compatibility')}
let old;
if(legacy){
  const base=await WebAssembly.compile(legacy);
  assert(!WebAssembly.Module.exports(base).some(x=>x.name==='public_delta_v1'));
  old=await engine(base);
}

const delta=cmd=>wire({...cmd,public_delta:true});
const run=(seed,character='ironclad',ascension=0)=>({cmd:'new_run',seed,character,ascension,final_act:false});
const step=index=>({cmd:'step',index});
const has=Object.hasOwn;
function sections(v){
  assert(Array.isArray(v.obs.map));
  assert(Array.isArray(v.obs.deck));
  assert.equal(v.deck_flags.length,v.obs.deck.length);
}

const stats={runs:0,steps:0,mapHits:0,mapChanges:0,deckHits:0,deckChanges:0,flagOnlyChanges:0};
let current,priorRun;
function start(cmd){
  const f=full(cmd),w=delta(cmd),j=fast(cmd);
  assert.deepEqual(fullWire(cmd),f);
  sections(w);
  assert.deepEqual(w,f);
  assert.deepEqual(j,f);
  if(old)assert.deepEqual(old(cmd),f);
  if(priorRun){
    assert.notEqual(j.obs.map,priorRun.obs.map,'no shared references across new_run');
    assert.notEqual(j.obs.deck,priorRun.obs.deck);
    assert.notEqual(j.deck_flags,priorRun.deck_flags);
  }
  priorRun=j;
  stats.runs++;
  current=j;
  return j;
}
function advance(cmd){
  const before=current,f=full(cmd),w=delta(cmd),j=fast(cmd);
  const mapHit=JSON.stringify(f.obs.map)===JSON.stringify(before.obs.map);
  const deckSame=JSON.stringify(f.obs.deck)===JSON.stringify(before.obs.deck);
  const flagsSame=JSON.stringify(f.deck_flags)===JSON.stringify(before.deck_flags);
  const deckHit=deckSame&&flagsSame;
  assert.equal(has(w.obs,'map'),!mapHit,'only transmit changed map');
  assert.equal(has(w.obs,'deck'),!deckHit,'only transmit changed deck');
  assert.equal(has(w,'deck_flags'),!deckHit,'deck and flags travel together');
  assert.deepEqual(fullWire(cmd),f);
  compactBytes+=wire.bytes;
  fullBytes+=fullWire.bytes;
  if(mapHit)w.obs.map=before.obs.map;
  if(deckHit){w.obs.deck=before.obs.deck;w.deck_flags=before.deck_flags}
  assert.deepEqual(w,f);
  assert.deepEqual(j,f);
  if(old)assert.deepEqual(old(cmd),f);
  assert.equal(j.obs.map===before.obs.map,mapHit);
  assert.equal(j.obs.deck===before.obs.deck,deckHit);
  assert.equal(j.deck_flags===before.deck_flags,deckHit);
  stats.steps++;
  stats[mapHit?'mapHits':'mapChanges']++;
  stats[deckHit?'deckHits':'deckChanges']++;
  if(deckSame&&!flagsSame)stats.flagOnlyChanges++;
  current=j;
  return j;
}

// A fixed seed and action indices for an actual Act 1 clear, ending at the Act 2 map.
// The test does not depend on a model, checkpoint, or a debug-only game command.
const actClear=[
  0,0,0,1,1,0,1,2,2,0,0,0,0,0,0,0,0,1,1,0,3,3,0,0,0,0,0,0,0,0,0,1,
  0,0,0,0,1,2,2,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,
  0,0,2,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,2,0,0,0,0,0,
  0,0,0,0,0,0,1,0,2,0,0,0,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  0,0,0,2,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,0,0,3,0,0,2,0,0,0,0,0,0,
  0,0,2,0,0,0,0,0,1,3,0,0,2,2,2,0,0,0,0,0,1,2,0,0,1,0,0,0,0,0,0,0,
  0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
];
const first=start(run(27));
const savedMap=structuredClone(first.obs.map),savedDeck=structuredClone(first.obs.deck);
for(const index of actClear)advance(step(index));
assert.equal(current.obs.act,2);
assert.equal(stats.mapChanges,1);
assert.equal(stats.steps,214);
assert.notDeepEqual(current.obs.map,first.obs.map);
assert.deepEqual(first.obs.map,savedMap,'retained replay map stays at its original value');
assert.deepEqual(first.obs.deck,savedDeck,'retained replay deck stays at its original value');
assert.throws(()=>{first.obs.map[0].edges[0][0]=999},TypeError);
assert.throws(()=>{first.obs.deck[0].name='bad'},TypeError);
assert.throws(()=>{first.deck_flags[0].bottled=true},TypeError);

for(const seed of [25,800008,800012]){
  start(seed===25?run(seed):run(seed,'silent',20));
  for(let i=0;i<300&&current.legal.length;i++){
    const index=Math.max(0,current.legal.findIndex(x=>x.public_attack));
    advance(step(index));
  }
}
assert(stats.deckChanges>0);
assert(stats.flagOnlyChanges>0,'Bottled Flame changes flags without changing DeckCard');
assert(stats.mapHits>0&&stats.deckHits>0);
assert(compactBytes<fullBytes);

// Mixed command modes, errors, and resets: no compact reply without a negotiated baseline.
const config=run(25);
sections(wire(config));
sections(delta(step(0)));
const err=delta(step(99999));
assert.match(err.error,/no legal action/);
assert.equal(wire({cmd:'log'}).steps.length,1);
const removed=delta(step(0));
assert(!has(removed.obs,'map'));
assert(has(removed.obs,'deck')&&has(removed,'deck_flags'));
const action={cmd:'step',action:removed.legal[0].action};
sections(wire(action));
sections(delta(step(0)));
const saved=wire({cmd:'save'});
sections(delta({cmd:'view'}));
sections(delta({cmd:'goto',index:0}));
sections(delta(step(0)));
sections(delta({cmd:'load',log:saved}));
sections(delta(step(0)));

const jf=fast(config),ff=full(config);
assert.deepEqual(jf,ff);
assert(!Object.isFrozen(ff.obs.map));
assert.throws(()=>fast(step(99999)),/no legal action/);
assert.deepEqual(fast({cmd:'step',action:ff.legal[0].action}),full(step(0)));
assert.deepEqual(fast({cmd:'load',log:saved}),full({cmd:'load',log:saved}));
assert.deepEqual(fast(step(0)),full(step(0)));
if(old){
  const x=old(config),y=old(step(0));
  sections(y);
  assert(!Object.isFrozen(x.obs.map));
  assert.notEqual(x.obs.map,y.obs.map);
}

console.log('v4 engine transport OK',JSON.stringify({...stats,compactBytes,fullBytes,legacy:!!old}));
