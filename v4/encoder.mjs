import {publicEvent} from './public-event.mjs';
import {DEFAULT_BINS,FeatureCodec,powers,sameRow} from './features.mjs';
import {frontier} from './map.mjs';
import {eventOptions,optionFeatures} from './events.mjs';

export function context(catalog,ascension,bins=DEFAULT_BINS,features=new FeatureCodec(catalog,bins)){
  return {catalog,ascension,features,board:new Map(),loc:null,deck:null};
}

export function rememberBoard(ctx,obs,event){
  if(event?.id!=='Match and Keep!')return;
  const loc=`${obs.act}:${obs.floor}`;
  if(loc!==ctx.loc){ctx.board.clear();ctx.loc=loc}
  for(const [i,card] of (event.cards??[]).entries())if(card)ctx.board.set(event.board?.[i],card);
}

// Full equality on hash collisions. Sorting preserves the earlier accumulation order.
function groupCards(variants){
  const buckets=new Map(),groups=[],indices=[];
  for(const variant of variants){
    let bucket=buckets.get(variant.hash);
    if(!bucket)buckets.set(variant.hash,bucket=[]);
    let group=bucket.find(entry=>sameRow(entry.variant.row,variant.row));
    if(!group){
      group={variant,count:0,index:0};bucket.push(group);groups.push(group);
    }
    group.count++;indices.push(group);
  }
  groups.sort((a,b)=>a.variant.sort<b.variant.sort?-1:a.variant.sort>b.variant.sort?1:0);
  for(let i=0;i<groups.length;i++)groups[i].index=i;
  return {groups,indices:indices.map(group=>group.index)};
}

function mainDeck(ctx,deck,flags){
  const cached=ctx.deck;
  if(cached?.variants.length===deck.length){
    let same=true;
    for(let i=0;i<deck.length;i++){
      if(ctx.features.card(deck[i],flags?.[i])!==cached.variants[i]){same=false;break}
    }
    if(same)return cached;
  }
  const variants=deck.map((card,i)=>ctx.features.card(card,flags?.[i]));
  return ctx.deck={variants,...groupCards(variants)};
}

// Instance references bind actions without embedding raw indices or scene roles as card identity.
export function encode(view,ctx){
  if(view.public_obs_rev!==1)throw Error('v4 requires public engine');
  const obs=view.obs,screen=obs.screen,combat=screen.combat,pub=view.public_combat;
  const {catalog,features}=ctx,objs=[];
  const relics=pub?.relics??view.relics,potions=pub?.potions??obs.potions;
  const event=screen.type==='event'?publicEvent(screen):null;
  const add=(base,kind,arg)=>objs.push({
    base,role:features.role(kind,arg),dynamic:kind==='global'||kind==='enemy'||kind==='event option'||kind==='attempts'
  })-1;
  const global=['screen:'+screen.type,'boss:'+obs.boss,['act',obs.act],['floor',obs.floor,15],
    ['ascension',ctx.ascension,10],['hp',combat?.player.hp??obs.hp,40],
    ['max hp',combat?.player.max_hp??obs.max_hp,40],['gold',combat?.player.gold??obs.gold,75],
    ['deck size',obs.deck.length,20]];
  for(const [key,on] of Object.entries(obs.keys??{}))if(on)global.push('key:'+key);
  if(combat){
    global.push(['energy',combat.player.energy,3],['block',combat.player.block,10],
      ['turn',combat.turn,4],...powers(combat.player.powers));
    for(const key of ['cards_turn','attacks_turn','powers_combat','manual_discards_turn','base_energy','times_hit']){
      global.push([key,pub[key],4]);
    }
    if(combat.choice)global.push('choice:'+combat.choice.kind,'pile:'+combat.choice.pile,['count',combat.choice.count]);
  }
  if(event)global.push('event:'+event.id,'stage:'+event.stage);
  if(screen.type==='grid')global.push('choice:'+screen.purpose,['count',screen.count]);
  add(features.row(...global),'global');
  const addGroup=({groups},zone)=>{
    const start=objs.length;
    for(const {variant,count} of groups)add(variant.row,zone,['copies',count,3]);
    return start;
  };
  const deck=mainDeck(ctx,obs.deck,view.deck_flags),deckStart=addGroup(deck,'deck');
  const relicIds=new Map();let bark=false,boots;
  for(const relic of relics){
    const ref=add(features.relic(relic.id,relic),'held relic');
    if(!relicIds.has(relic.id))relicIds.set(relic.id,ref);
    if(relic.id==='SacredBark')bark=true;
    if(relic.id==='WingedGreaves'&&!boots)boots=relic;
  }
  const potionRefs=potions.map(id=>add(id?features.potion(id):features.single('empty'),'potion slot'));
  const hand=(combat?.hand??[]).map((card,i)=>{
    return add(features.card(card,pub.hand_flags?.[i]).row,'hand',card.playable&&'playable');
  });
  const enemies=new Map();
  for(const enemy of combat?.monsters??[]){
    const known=enemy.intent!=='Unknown';
    const ref=add(features.row('enemy:'+enemy.name,'intent:'+enemy.intent,'alive:'+enemy.alive,
      enemy.half_dead&&'reviving',['hp',enemy.hp,40],['max hp',enemy.max_hp,40],['block',enemy.block,10],
      ['intent damage',known?enemy.intent_damage:null,10],['intent hits',known?enemy.intent_hits:null],
      ...powers(enemy.powers)),'enemy');
    enemies.set(enemy.id,{ref,enemy});
  }
  if(combat){
    for(const zone of ['draw','discard','exhaust']){
      const cards=view.piles?.[zone]??combat[zone+'_pile']??[];
      addGroup(groupCards(cards.map(card=>features.card(card))),zone);
    }
    for(const [i,card] of (pub.known_draw_top??[]).entries()){
      add(features.card(card).row,'known top',['position',i+1]);
    }
  }
  const choices=(combat?.choice?.options??[]).map(card=>add(features.card(card).row,'selectable card'));
  const routeRefs=new Map();
  for(const entry of frontier(obs,relics,ctx,boots??null)){
    const ref=add(null,'route',['flight cost',entry.flight]);
    objs[ref].route=entry.route;routeRefs.set(entry.x,ref);
  }
  const menu={},eventObjects=[];
  const offer=(kind,list,fn)=>{menu[kind]=(list??[]).map((item,i)=>item==null?null:fn(item,i))};
  const itemRow=(type,item)=>type==='card'?features.card(item.card).row:
    type==='potion'?features.potion(item.id):features.relic(item.id);
  if(screen.type==='shop'){
    for(const kind of ['card','potion','relic']){
      offer('buy_'+kind,screen[kind+'s'],item=>add(itemRow(kind,item),'shop',['price',item.price,75]));
    }
  }
  if(screen.type==='card_reward')offer('pick_card',screen.cards,card=>add(features.card(card).row,'offer'));
  if(screen.type==='boss_relic')offer('boss_relic',screen.relics,id=>add(features.relic(id),'offer'));
  if(screen.type==='rewards')offer('take_reward',screen.items,item=>add(
    item.type==='potion'||item.type==='relic'?itemRow(item.type,item):
      features.row('reward:'+item.type,['gold',item.amount,50]),'reward'
  ));
  if(event){
    rememberBoard(ctx,obs,event);
    if(event.id==='Match and Keep!'){
      for(const [i,card] of ctx.board)add(features.card(card).row,'revealed tile','tile:'+i);
      if(event.stage===2)add(features.row(['remaining',event.n[0]]),'attempts');
    }
    const binding=eventOptions(event,obs,ctx.ascension,features);
    offer('event_choice',event.options,(opt,i)=>{
      if(event.id==='The Library'&&event.stage===1&&/^take/i.test(opt.label)&&event.cards?.[i]){
        eventObjects[i]=add(features.card(event.cards[i]).row,'event book');
      }
      return add(features.row(...optionFeatures(event,i,obs,ctx.ascension,features,binding)),
        'event option',opt.enabled&&'enabled');
    });
  }
  const actions=view.legal.map(({action,label,public_attack:preview})=>{
    const move=action.action??action,args=['action:'+move.type],refs=[];
    const ref=index=>{if(Number.isInteger(index))refs.push(index)};
    const refDeck=index=>{if(deck.indices[index]!==undefined)ref(deckStart+deck.indices[index])};
    ref(menu[move.type]?.[move.index]);
    if(move.type==='play_card'){
      ref(hand[move.hand_index]);args.push(['cost:energy',combat.hand[move.hand_index]?.cost,3]);
    }
    if(move.type==='path')ref(routeRefs.get(move.x));
    if(move.type==='choose')for(const i of move.indices??[])ref(choices[view.choice_options?.indexOf(i)]);
    if(move.type==='select')for(const i of move.indices??[])refDeck(i);
    if(move.type==='use_potion'||move.type==='discard_potion'){
      ref(potionRefs[move.slot]);
      if(move.type==='use_potion'){
        const potency=catalog.potions?.[potions[move.slot]]?.potency;
        args.push(['effective potency',potency*(bark?2:1),15]);
      }
    }
    if(move.type==='purge')args.push(['cost:gold',screen.purge_cost,50]);
    if(move.type==='neow')args.push('neow:'+(screen.options?.[move.option]??label));
    if(move.type==='event_choice'&&event){
      const text=event.options[move.index]?.label??'';
      ref(eventObjects[move.index]);
      if(event.id==="N'loth"&&/^trade/i.test(text))ref(relicIds.get(event.relics?.[move.index]));
      if(event.id==='Falling'||event.id==='WeMeetAgain'){
        const name=event.id==='Falling'&&/^lose /i.test(text)?text.slice(5):
          /^give a card/i.test(text)?event.give_card:null;
        if(name){
          let match=-1;
          for(let i=0;i<obs.deck.length;i++)if(obs.deck[i].name===name||obs.deck[i].id===name){
            if(match!==-1){match=-1;break}match=i;
          }
          if(match>=0)refDeck(match);else args.push('offered card:'+name);
        }
        if(/^give a potion/i.test(text))ref(potionRefs[potions.indexOf(event.potion)]);
      }
    }
    const target=enemies.get(move.target),enemy=target?.enemy;
    if(preview){
      args.push(['displayed hits',preview.hits],['displayed damage per hit',preview.display_damage,10],
        preview.all&&'all enemies',preview.random_target&&'random target');
      // Panel comparison only: never treat it as guaranteed damage or a simulated kill.
      if(enemy&&preview.hits===1&&Number.isFinite(preview.display_damage)){
        const afterBlock=Math.max(0,preview.display_damage-enemy.block);
        args.push(['panel absorbed by block',Math.min(enemy.block,preview.display_damage),10],
          ['panel damage after block',afterBlock,10],afterBlock>=enemy.hp&&'panel reaches current hp');
      }
    }
    const button=!refs.length&&move.type!=='event_choice'&&move.type!=='path'?label:null;
    const stable=!preview&&(args.length===1||(move.type==='play_card'&&button===null&&args.length===2));
    return {row:features.action(args,button,preview),refs,target:target?.ref??null,dynamic:!stable};
  });
  return {branch:combat?'combat':'management',objects:objs,actions};
}
