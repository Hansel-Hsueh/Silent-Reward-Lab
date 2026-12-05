import {actionText,cardName,cardType,displayCost,gameName,intentName,potionName,sceneName} from './game-zh.mjs';

const el=(tag,text,cls)=>{
  const node=document.createElement(tag);
  if(text!=null)node.textContent=text;
  if(cls)node.className=cls;
  return node;
};
function percent(prob){
  const p=100*prob;
  if(p===0||p===100)return p+'%';
  if(p<.01)return p.toPrecision(2)+'%';
  if(p>=99.995)return '>99.99%';
  return p.toFixed(2)+'%';
}
const effects=powers=>powers?.map(p=>gameName(p.id)+' '+p.amount).join(' · ');

function sceneView(scene){
  const root=document.createDocumentFragment(),hud=el('div',null,'replay-hud');
  const chips=[['生命',scene.hp+'/'+scene.maxHP,'hp'],['金币',scene.gold,'gold'],['牌组',scene.deck+' 张']];
  if(scene.energy!=null)chips.splice(1,0,['能量',scene.energy,'energy'],['格挡',scene.block,'block']);
  for(const [label,value,tone] of chips){
    const chip=el('span',null,'replay-chip'+(tone?' '+tone:''));
    chip.append(el('span',label),el('strong',value));hud.append(chip);
  }
  root.append(hud);
  if(scene.event)root.append(el('p','事件：'+gameName(scene.event)));
  if(scene.type==='map'&&scene.boss)root.append(el('p','本幕首领：'+gameName(scene.boss)));
  const rest=[];
  if(scene.potions.length)rest.push('药水：'+scene.potions.map(potionName).join('、'));
  const state=effects(scene.powers);
  if(state)rest.push('状态：'+state);
  if(rest.length)root.append(el('p',rest.join('　')));
  if(scene.hand){
    root.append(el('h4','敌方'));
    const monsters=el('div',null,'replay-tiles');
    for(const enemy of scene.enemies){
      const tile=el('div',null,'replay-tile');
      const hit=enemy.intent!=='Unknown'&&enemy.intent_damage>=0&&enemy.intent_hits>0?
        ' '+enemy.intent_damage+(enemy.intent_hits>1?' × '+enemy.intent_hits:''):'';
      tile.append(el('strong',gameName(enemy.name)),
        el('span','生命 '+enemy.hp+'/'+enemy.max_hp+(enemy.block?' · 格挡 '+enemy.block:'')),
        el('span',(enemy.half_dead?'复苏中':intentName(enemy.intent)+hit),'replay-intent'));
      const state=effects(enemy.powers);if(state)tile.append(el('small',state));
      tile.title=enemy.name;monsters.append(tile);
    }
    if(scene.enemies.length)root.append(monsters);
    else root.append(el('p','场上无敌人'));
    root.append(el('h4','手牌'));
    const hand=el('div',null,'replay-tiles');
    for(const card of scene.hand){
      const tile=el('div',null,'replay-tile replay-card');
      const cost=displayCost(card.cost);
      tile.append(el('strong',cardName(card)),el('span',
        [cardType(card.card_type),cost!=null?'能量 '+cost:null].filter(Boolean).join(' · ')));
      const stats=[];
      if(card.damage>0)stats.push('伤害 '+card.damage);
      if(card.block>0)stats.push('格挡 '+card.block);
      if(stats.length)tile.append(el('span',stats.join(' · ')));
      if(!card.playable)tile.append(el('small','当前不可打出'));
      tile.title=card.name;hand.append(tile);
    }
    root.append(scene.hand.length?hand:el('p','当前没有手牌'));
    root.append(el('p',[
      ['抽牌堆',scene.draw],['弃牌堆',scene.discard],['消耗堆',scene.exhaust]
    ].filter(([,count])=>count!=null).map(([label,count])=>label+' '+count).join(' · ')));
  }
  return root;
}

export function renderStep({move,scene:sceneBox,actions:table,count},row,index,total){
  if(!row){
    move.textContent='此种子没有可回看的决策';
    sceneBox.replaceChildren();table.replaceChildren();count.textContent='所有行动';return;
  }
  const {scene,actions}=row,chosen=actions.find(a=>a.chosen);
  move.textContent='第 '+(index+1)+' / '+total+' 步 · 第 '+scene.act+' 幕 / 第 '+row.floor+' 层 · '+
    sceneName(scene.type)+(scene.turn!=null?' · 第 '+scene.turn+' 回合':'')+'\n'+
    '实际行动：'+actionText(chosen)+' · 策略概率 '+percent(chosen.prob)+
    '　｜　局面估值 '+row.value.toFixed(3)+'　即时奖励 '+row.r.toFixed(3);
  sceneBox.replaceChildren(sceneView(scene));
  const body=document.createDocumentFragment();
  for(const a of actions){
    const tr=el('tr',null,a.chosen?'replay-chosen':a.excluded?'replay-excluded':null);
    const action=el('td',actionText(a));
    const details=[];
    if(a.type==='play_card'){
      const cost=displayCost(a.card?.cost);
      if(cost!=null)details.push('手牌 '+(a.slot+1),'能量 '+cost);
    }
    if(a.damage)details.push('面板伤害 '+a.damage.perHit+(a.damage.hits>1?' × '+a.damage.hits:''));
    if(details.length)action.append(el('small',details.join(' · ')));
    action.title=a.label;
    const probability=el('td',percent(a.prob),'replay-prob');
    probability.title='模型概率：'+a.prob;
    tr.append(el('td',a.index+1),action,probability,el('td',a.chosen?'已选':a.excluded?'已过滤':''));
    body.append(tr);
  }
  table.replaceChildren(body);
  table.closest('.replay-table').scrollTop=0;
  count.textContent='所有行动 · '+actions.length+' 项'+(actions.length!==row.choices?'（'+row.choices+' 项参与决策）':'');
}
