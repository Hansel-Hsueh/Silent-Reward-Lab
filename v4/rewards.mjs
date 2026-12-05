import schema from './reward-schema.json' with {type:'json'};
import {defaults,names} from '../policy.mjs';
import {resetHistory} from './progress.mjs';

export const {baseCount,min,max}=schema;
export const labels=[...names,...schema.extra.map(([,label])=>label)];
export const defaultRecipe=[...defaults,...schema.extra.map(()=>0)];
export const rewardGroups=[
  ['结局与生命',[0,1,3,4]],
  ['楼层与 Boss',[2,8,9,10,5,6,7]],
  ['构筑与资源',schema.extra.map((_,i)=>baseCount+i)]
];

export function normalizeRecipe(cfg){
  if(!Array.isArray(cfg)||(cfg.length!==baseCount&&cfg.length!==labels.length)){
    throw Error('v4 奖励配方长度不符');
  }
  const result=defaultRecipe.slice();
  for(let i=0;i<cfg.length;i++){
    const weight=cfg[i];
    if(!Number.isFinite(weight)||weight<min||weight>max)throw Error(`${labels[i]}权重须在 ${min} 至 ${max} 之间`);
    result[i]=weight;
  }
  return result;
}

const empty=[];
function identity(item){return typeof item==='string'?item:item?.id}
// Inventory differences by identity and multiplicity; ignore counters, slot moves and empty slots.
function acquired(before,after){
  let i=0;
  while(i<before.length&&i<after.length&&identity(before[i])===identity(after[i]))i++;
  if(i===after.length)return 0;
  const available=new Map();
  for(let j=i;j<before.length;j++){
    const id=identity(before[j]);
    if(id)available.set(id,(available.get(id)??0)+1);
  }
  let gains=0;
  for(;i<after.length;i++){
    const id=identity(after[i]);
    if(!id)continue;
    const remaining=available.get(id)??0;
    if(remaining)available.set(id,remaining-1);else gains++;
  }
  return gains;
}
export function appendResources(events,before,after,chosen){
  const a=before.obs,b=after.obs;
  const cards=b.deck.length-a.deck.length;
  const gold=(b.screen.combat?.player.gold??b.gold)-(a.screen.combat?.player.gold??a.gold);
  const relics=acquired(before.public_combat?.relics??before.relics??empty,
    after.public_combat?.relics??after.relics??empty);
  const potions=acquired(before.public_combat?.potions??a.potions??empty,
    after.public_combat?.potions??b.potions??empty);
  const type=(chosen.action??chosen).type;
  events.push(Math.max(0,cards),Math.max(0,-cards),relics,Math.max(0,gold),Math.max(0,-gold),
    potions,+(type==='use_potion'),+(type==='discard_potion'));
}
export const rewardRules={normalize:normalizeRecipe,append:appendResources};

export function applyRecipe(state,cfg){
  const recipe=normalizeRecipe(cfg);
  if(recipe.every((weight,i)=>weight===state.settings.cfg[i]))return false;
  state.settings.cfg=recipe;
  // These aggregates carry rewards but not the underlying event counts; they cannot be rescored.
  resetHistory(state.progress);
  return true;
}
