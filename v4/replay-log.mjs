// Only fields visible at the decision; don't store raw engine views or hidden state.
export function replayDecision(view,allowed,probs,chosen){
  const {obs}=view,screen=obs.screen,combat=screen.combat,pub=view.public_combat;
  const player=combat?.player,hand=combat?.hand??[],enemies=combat?.monsters??[];
  const potions=(pub?.potions??obs.potions??[]).map((id,i)=>id==null?null:{id,name:view.potions_now?.[i]??id});
  const scene={type:screen.type,act:obs.act,maxHP:player?.max_hp??obs.max_hp,
    hp:player?.hp??obs.hp,gold:player?.gold??obs.gold,potions,deck:obs.deck.length,
    event:screen.type==='event'?screen.id:null,boss:obs.boss};
  if(combat)Object.assign(scene,{
    turn:combat.turn,energy:player.energy,block:player.block,powers:player.powers,
    hand,enemies:enemies.filter(e=>e.alive||e.half_dead),choice:combat.choice?.kind,
    draw:combat.draw_pile?.length,discard:combat.discard_pile?.length,exhaust:combat.exhaust_pile?.length
  });
  let slot=0;
  const actions=view.legal.map(({action,label,public_attack},index)=>{
    const move=action.action??action,{type}=move,excluded=allowed!==null&&allowed[slot]!==index;
    const a={index,type,label,prob:excluded?0:probs[slot++],chosen:index===chosen,excluded};
    if(move.target!=null)a.target=enemies.find(e=>e.id===move.target);
    if(public_attack?.display_damage!=null)a.damage={perHit:public_attack.display_damage,hits:public_attack.hits};
    switch(type){
      case 'play_card':a.card=hand[move.hand_index];a.slot=move.hand_index;break;
      case 'use_potion':case 'discard_potion':a.item=potions[move.slot];a.slot=move.slot;break;
      case 'select':
        a.cards=move.indices.map(i=>obs.deck[i]).filter(Boolean);a.purpose=screen.purpose;break;
      case 'choose':
        a.cards=move.indices.map(i=>combat?.choice?.options[view.choice_options?.indexOf(i)]).filter(Boolean);
        a.purpose=combat?.choice?.kind;a.n=move.indices.length;break;
      case 'path':a.room=screen.next?.find(node=>node.x===move.x)?.room;a.column=move.x+1;break;
      case 'take_reward':{
        const item=screen.items[move.index];
        // A card reward's contents are not part of this decision.
        if(item)a.item={type:item.type,id:item.id,name:item.name,amount:item.amount};
        break;
      }
      case 'pick_card':a.card=screen.cards[move.index];break;
      case 'buy_card':case 'buy_relic':case 'buy_potion':{
        const item=screen[type.slice(4)+'s'][move.index];
        if(item){a.item={id:item.id,name:item.name};a.card=item.card;a.price=item.price}
        break;
      }
      case 'purge':a.price=screen.purge_cost;break;
      case 'boss_relic':a.item={id:screen.relics[move.index]};break;
      case 'event_choice':a.option=screen.options[move.index]?.label;break;
      case 'neow':a.option=screen.options[move.option];break;
    }
    return a;
  });
  return {scene,actions};
}
