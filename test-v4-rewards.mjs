import assert from 'node:assert/strict';
import {episode,defaults} from './policy.mjs';
import {appendResources,applyRecipe,defaultRecipe,normalizeRecipe,rewardRules} from './v4/rewards.mjs';
import {fresh,save,load} from './v4/train.mjs';

const base=(deck=['Strike'],gold=10,potions=['A',null],relics=['R'])=>({
  obs:{deck,gold,potions,keys:{},hp:30,floor:1,act:1,screen:{type:'map'}},relics:relics.map(id=>({id}))
});
const delta=(a,b,type='proceed')=>{
  const values=[];appendResources(values,a,b,{action:{type}});return values;
};
const start=base(),gift=base(['Strike','Defend'],30,['A','B'],['R','R']);
assert.deepEqual(delta(start,gift),[1,0,1,20,0,1,0,0]);
const shop=base(['Defend'],4,[null,'B'],['R','R']);
assert.deepEqual(delta(gift,shop,'discard_potion'),[0,1,0,0,26,0,0,1]);
const same=base(['Defend+'],4,['B',null],['R','R']);
same.relics[0].counter=3;same.obs.hand=['Strike','Strike'];
assert.deepEqual(delta(shop,same),Array(8).fill(0));
// In combat the public live inventory takes precedence over stale outer snapshots.
const combat=structuredClone(same);
combat.obs.gold=999;combat.obs.screen={type:'combat',combat:{player:{gold:4}}};
combat.obs.potions=['Hidden'];combat.public_combat={potions:[null,'B'],relics:same.relics};
assert.deepEqual(delta(same,combat),Array(8).fill(0));
const drink=base(['Defend+'],4,[null,null],['R','R']);
assert.deepEqual(delta(combat,drink,'use_potion'),[0,0,0,0,0,0,1,0]);

const reward=defaultRecipe.map(()=>0);
reward.splice(11,8,1,2,3,.1,-.1,4,5,-1);
function scripted(cfg,rules){
  let step=0;const views=[start,gift,shop],seen=[];
  const call=cmd=>{
    const view=views[cmd.cmd==='new_run'?0:++step];
    return {...view,outcome:step===2?'Lost':null,legal:[{action:{type:step===1?'discard_potion':'proceed'},label:'ok'}]};
  };
  const agent={pick:()=>({i:0,p:[1]}),transition(_a,_act,_b,r){seen.push(r)},finish(){}};
  const result=episode(call,[],1,cfg,{agent,train:true,record:true,rewardRules:rules});
  assert.deepEqual(result.log.map(row=>row.r),seen);
  return result;
}
const outcome=scripted(reward,rewardRules);
assert.deepEqual(outcome.counts.slice(11),[1,1,1,20,26,1,0,1]);
assert.ok(Math.abs(outcome.log[0].r-10)<1e-12);
assert.ok(Math.abs(outcome.log[1].r+1.6)<1e-12);
assert.ok(Math.abs(outcome.total-8.4)<1e-12);
const legacy=scripted(defaults,null),migrated=scripted(defaults,rewardRules);
assert.equal(legacy.total,migrated.total);
assert.deepEqual(legacy.log.map(row=>row.r),migrated.log.map(row=>row.r));
const state=fresh({d:32});state.progress.train.push({seq:1});
assert.equal(applyRecipe(state,defaults),false);
assert.equal(state.progress.train.length,1);
const w=state.model.w,opt=state.opt;
assert.equal(applyRecipe(state,reward),true);assert.equal(state.progress.train.length,0);
assert.equal(state.model.w,w);assert.equal(state.opt,opt);
const ck=save(state);assert.deepEqual(load(ck).settings.cfg,reward);
assert.deepEqual(load({...ck,settings:{...ck.settings,cfg:defaults}}).settings.cfg,defaultRecipe);
for(const cfg of [[1],Array(19),[...defaults,...Array(8).fill(101)],[...defaults,...Array(8).fill(null)]]){
  assert.throws(()=>normalizeRecipe(cfg));
}
console.log('PASS: v4 permanent card and inventory changes, live public combat values, ledger, recipe migration and scope');
