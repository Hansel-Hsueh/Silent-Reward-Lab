import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {engine} from './engine.mjs';
import {fresh,rollout,run,save} from './v4/train.mjs';
import {presets} from './v4/shape.mjs';
import {FIXED_SEED,SEED_STRIDE} from './v4/progress.mjs';
import {ValidationReplay} from './v4/validation-replay.mjs';
import {replayDecision} from './v4/replay-log.mjs';
import {actionText,cardName} from './workbench/game-zh.mjs';

const call=await engine(readFileSync(new URL('./sts-public.wasm',import.meta.url)));
const state=fresh({shape:presets.small,ascension:0,cap:55});
const rows=Array.from({length:5},(_,i)=>
  rollout(call,state.model,state.settings,FIXED_SEED+i*SEED_STRIDE,{record:i===0}));
const expected=rollout(call,state.model,state.settings,rows.at(-1).seed,{record:true});
assert.equal(expected.log.length,expected.steps);
assert.ok(expected.log.some(step=>step.scene.hand?.length));
assert.ok(expected.log.some(step=>step.actions.length>1));
for(const step of expected.log){
  const selected=step.actions.filter(a=>a.chosen);
  assert.equal(selected.length,1);
  assert.equal(selected[0].prob,step.prob);assert.equal(selected[0].label,step.action);
  assert.equal(selected[0].prob,Math.max(...step.actions.map(a=>a.prob)));
  assert.equal(step.actions.filter(a=>!a.excluded).length,step.choices);
  assert.ok(Math.abs(step.actions.reduce((sum,a)=>sum+a.prob,0)-1)<1e-12);
  assert.ok(step.actions.every(a=>a.prob>=0&&a.prob<=1));
}
const playback=new ValidationReplay(state,rows,19);
assert.deepEqual(playback.summary.seeds.map(r=>r.seed),rows.map(r=>r.seed));
assert.equal(playback.summary.seq,0);
assert.equal(playback.at(()=>assert.fail('first seed should already be recorded'),0).log,rows[0].log);
assert.throws(()=>playback.at(call,1,20),/最近/);assert.throws(()=>playback.at(call,5),/最近/);
run(call,state); // The active weights and Adam now differ from validation.
state.settings.cap=1;
state.settings.cfg.fill(0);
const after=save(state);
assert.deepEqual(playback.at(call,4,19).log,expected.log);
assert.deepEqual(playback.at(()=>assert.fail('selected seed should be cached'),4).log,expected.log);
for(let i=1;i<4;i++)playback.at(call,i);
assert.equal(playback.logs.size,3);
assert.ok(!playback.logs.has(0));
assert.deepEqual(playback.at(call,0).log,rows[0].log);
assert.deepEqual(save(state),after);

const rewards={type:'rewards',items:[{type:'cards'},{type:'gold',amount:15}]};
const {actions}=replayDecision({
  obs:{screen:rewards,deck:[],potions:[]},
  legal:[
    {action:{type:'take_reward',index:0},label:'Open the card reward'},
    {action:{type:'take_reward',index:1},label:'Take 15 gold'},
    {action:{type:'proceed'},label:'Proceed'}
  ]
},[1,2],[.7,.3],1);
assert.deepEqual(actions.map(({index,prob,chosen,excluded})=>[index,prob,chosen,excluded]),[
  [0,0,false,true],[1,.7,true,false],[2,.3,false,false]
]);
assert.equal(actionText(actions[1]),'拾取 15 金币');
assert.equal(cardName({id:'Strike_G',name:'Strike+',upgraded:true}),'打击+');
assert.equal(cardName({id:'Unknown',name:'Unknown card'}),'Unknown card');
console.log('PASS: all candidates and filtered indices, lazy seed replay from frozen validation, localized labels');
