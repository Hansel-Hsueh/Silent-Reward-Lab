// Keep boss slots 5..7 and the old first five positions stable. Slots 8..10 split out Acts II–IV.
export const FLOOR_SLOTS=[2,8,9,10];
export const names=['碎心','未碎心结局','第一幕每升一层','首次取得一把钥匙','每损失 1 HP','通过第一幕 Boss','通过第二幕 Boss','通过第三幕 Boss','第二幕每升一层','第三幕每升一层','第四幕每升一层'];
export const defaults=[10,-1,.04,.35,-.01,1,2,3,.04,.04,.04];
export const DEFAULT_CAP=2200, DEFAULT_GAMMA=.997, DEFAULT_LR=.001;
export function checkLR(lr){if(lr===undefined)return DEFAULT_LR;if(!Number.isFinite(lr)||lr<1e-8||lr>1)throw Error('学习率须为 0.00000001 到 1 之间的有限数值');return lr}
export function checkAscension(n=20){if(!Number.isInteger(n)||n<0||n>20)throw Error('进阶难度须为 0–20 的整数');return n}
export function checkEvalAscension(n=null){return n===null?null:checkAscension(n)}
export function checkGamma(n){if(!Number.isFinite(n)||n<0||n>1)throw Error('折扣因子 γ 须为 0 到 1 之间的数（含两端）');return n}
export function checkCap(n){if(!Number.isInteger(n)||n<1||n>10000)throw Error('每局步数上限须为 1–10000 的整数');return n}
export function won(v){return v.outcome==='Won' && v.obs.act===4}
export function rewardConfig(cfg){
 if(!Array.isArray(cfg)||![5,8,names.length].includes(cfg.length)||!Array.from(cfg).every(x=>Number.isFinite(x)&&Math.abs(x)<=100))throw Error('无效的奖励配方');
 if(cfg.length===names.length)return cfg;
 const old=cfg.length===5?[...cfg,0,0,0]:cfg;
 return [...old,old[2],old[2],old[2]];
}
// Map y=15 is the act boss room in the pinned simulator; floor alone also matches unrelated fights.
// Acts I/II go directly to rewards. Act III resolves to Act IV or non-Heart victory, not a reward menu.
function clearedBoss(a,b){
 const o=a.obs,p=b.obs;
 if(o.screen?.type!=='combat'||o.pos?.[1]!==15)return 0;
 if(o.act===1||o.act===2)return !b.outcome&&p.act===o.act&&p.screen?.type==='rewards'?o.act:0;
 return o.act===3&&(p.act===4||p.act===3&&b.outcome==='Won')?3:0;
}
export function events(a,b,end){
 const o=a.obs,p=b.obs,boss=clearedBoss(a,b),up=Math.max(0,p.floor-o.floor);
 // The final Act III fight enters its victory/door floor *before* next_act() presents the empty Act IV map.
 const floorAct=boss===3&&p.act===4&&p.screen.type==='map'&&p.pos==null?3:p.act;
 const e=[+won(b),+(end&&!won(b)),0,Object.keys(p.keys).filter(k=>p.keys[k]&&!o.keys[k]).length,Math.max(0,o.hp-p.hp),+(boss===1),+(boss===2),+(boss===3),0,0,0];
 if(up)e[FLOOR_SLOTS[floorAct-1]]=up;
 return e;
}
export function flatFloors(cfg){return cfg[8]===cfg[2]&&cfg[9]===cfg[2]&&cfg[10]===cfg[2]}
function score(e,c,flat){
 // Preserve the old multiply/add order, even for non-binary-exact uniform coefficients like 0.04.
 const floors=flat?(e[2]+e[8]+e[9]+e[10])*c[2]:(e[2]*c[2]+e[8]*c[8]+e[9]*c[9]+e[10]*c[10]);
 let sum=e[0]*c[0]+e[1]*c[1]+floors;
 for(let k=3;k<8;k++)sum+=e[k]*c[k];
 for(let k=11;k<c.length;k++)if(c[k]!==0)sum+=e[k]*c[k];
 return sum;
}
export function rng(seed){let x=seed>>>0;return ()=>{x=(Math.imul(x,1664525)+1013904223)>>>0;return x/4294967296}}

// Skipping a card offer returns to the rewards screen without consuming it.
// Remember that choice only for an unchanged reward menu; keep other rewards available.
function rewardMenu(v){return v.obs.screen.type==='rewards'?JSON.stringify([v.obs.act,v.obs.floor,v.obs.screen.items,v.obs.deck.length,v.obs.hp,v.obs.gold,v.obs.relics,v.obs.potions]):null}
export function episode(call,w,seed,cfg,options={}){
 const {train=false,record=false,cap=DEFAULT_CAP,gamma=DEFAULT_GAMMA,lr,gradient=null,
  agent=null,inspectStep=-1,actionSeed=seed,ascension=20,rewardRules=null,describeDecision=null}=options;
 checkAscension(ascension);checkCap(cap);
 cfg=rewardRules?rewardRules.normalize(cfg):rewardConfig(cfg);
 const flat=flatFloors(cfg),random=rng(actionSeed^0x18fdb),log=[];
 const counts=new Array(cfg.length).fill(0),skipped=new Set();
 let v=call({cmd:'new_run',seed,character:'silent',ascension,final_act:true});
 let steps=0,menu=null,pending=null;
 while(!v.outcome&&steps<cap){
  if(!v.legal.length)throw Error('非终局无合法动作');
  const key=rewardMenu(v);
  if(key!==null&&key!==menu){menu=key;skipped.clear()}
  let allowed=null;
  if(key!==null&&skipped.size){
   allowed=v.legal.map((_,j)=>j).filter(j=>{
    const a=v.legal[j].action;return !(a.type==='take_reward'&&skipped.has(a.index));
   });
   if(!allowed.length)allowed=null;
  }
  const view=allowed?{...v,legal:allowed.map(j=>v.legal[j])}:v;
  const {i,f,p,extra}=agent.pick(view,random,!train,steps,steps===inspectStep);
  if(steps===inspectStep&&agent)return {input:agent.inspect()};
  const idx=allowed?allowed[i]:i,chosen=v.legal[idx].action,b=call({cmd:'step',index:idx});
  if(key!==null){
   pending=chosen.type==='take_reward'&&b.obs.screen.type==='card_reward'?chosen.index:null;
   if(pending===null&&b.obs.screen.type!=='rewards'){menu=null;skipped.clear()}
  }else if(v.obs.screen.type==='card_reward'){
   if(pending!==null&&chosen.type==='skip_cards'&&rewardMenu(b)===menu)skipped.add(pending);
   pending=null;
  }
  steps++;
  const e=events(v,b,!!b.outcome||steps===cap);
  if(rewardRules)rewardRules.append(e,v,b,chosen);
  const r=score(e,cfg,flat);
  for(let k=0;k<e.length;k++)counts[k]+=e[k];
  agent.transition(v,chosen,b,r);
  if(record)log.push({...extra,floor:v.obs.floor,hp:v.obs.hp,action:view.legal[i].label,prob:p[i],r,e,
   choices:view.legal.length,...describeDecision?.(v,allowed,p,idx)});
  v=b;
 }
 if(train)agent.finish();
 return {seed,ascension,act:v.obs.act,floor:v.obs.floor,win:+won(v),steps,counts,total:score(counts,cfg,flat),
  log,stop:v.outcome||'步数上限'};
}
