// Adapters for the 51 catalogued events. Stage + public option prefix, never an
// engine outcome/seed. Clauses encode contingency separately from magnitude.
import {eventOutcome} from '../sim-public/events.mjs';
import {rules} from './features.mjs';
const registry={
 'Big Fish':{'banana':'heal','donut':'gain max hp','box':'gain random relic & add Regret'},
 'The Cleric':{'heal for':'pay gold & heal','purify':'pay gold & choose remove card'},
 'Dead Adventurer':{search:'chance fight elite | otherwise search body',fight:'start combat'},
 'Golden Idol':{'take the idol':'gain Golden Idol & next choice trap',outrun:'add Injury',smash:'damage self',hide:'lose max hp'},
 'Golden Wing':{pray:'lose hp & choose remove card',destroy:'gain random range gold'},
 'World of Goop':{'gather gold':'gain gold & lose hp',leave:'event exit'},'Liars Game':{agree:'gain gold & add Doubt'},
 'Living Wall':{forget:'choose remove card',change:'choose transform card',grow:'choose upgrade card'},
 Mushrooms:{stomp:'start combat > win gold & win Odd Mushroom',eat:'heal & add Parasite'},
 'Scrap Ooze':{'reach inside':'pay hp & chance random relic | otherwise retry higher cost'},
 'Shining Light':{enter:'pay hp & upgrade two random cards'},'Match and Keep!':{},
 'Golden Shrine':{pray:'gain gold',desecrate:'gain gold & add Regret'},Transmorgrifier:{pray:'choose transform card'},Purifier:{pray:'choose remove card'},'Upgrade Shrine':{pray:'choose upgrade card'},
 'Wheel of Change':{spin:'random gold | relic | heal | curse | remove card | damage self'},
 'Accursed Blacksmith':{forge:'choose upgrade card',rummage:'gain Warped Tongs & add Pain'},
 'Bonfire Elementals':{approach:'next choice offer card',offer:'remove chosen card > conditional reward by rarity'},
 'Fountain of Cleansing':{drink:'remove removable curses'},FaceTrader:{touch:'gain gold & damage self',trade:'gain random face relic'},Lab:{search:'gain random potions'},NoteForYourself:{take:'gain offered card > choose give card'},
 WeMeetAgain:{'give a potion':'give offered potion & gain random relic','give gold':'pay gold & gain random relic','give a card':'give offered card & gain random relic',attack:'exit'},
 'The Woman in Blue':{'20 gold':'pay gold & gain random potion','30 gold':'pay gold & gain random potions','40 gold':'pay gold & gain random potions',leave:'exit'},
 Addict:{pay:'pay gold & gain random relic',rob:'gain random relic & add Shame'},'Back to Basics':{elegance:'choose remove card',simplicity:'upgrade all Strike and Defend'},Beggar:{give:'pay gold > choose remove card',continue:'choose remove card'},
 Colosseum:{fight:'start combat > win next choice',cowardice:'exit',victory:'start combat > win gold & win relics'},'Cursed Tome':{read:'next choice read',continue:'pay hp > next choice','take the book':'pay hp & gain random book relic','stop reading':'lose hp'},
 'Drug Dealer':{obtain:'gain J.A.X.',transform:'choose transform two cards',mutagenic:'gain Mutagenic Strength'},'Forgotten Altar':{offer:'give Golden Idol & gain Bloody Idol',sacrifice:'gain max hp & damage self',desecrate:'add Decay'},Ghosts:{accept:'lose max hp & gain Apparitions'},
 'Masked Bandits':{pay:'lose all gold',fight:'start combat > win gold & win Red Mask'},Nest:{smash:'gain gold',stay:'damage self & gain Ritual Dagger'},'The Library':{read:'next choice card offer',sleep:'heal',take:'gain offered card'},'The Mausoleum':{open:'gain random relic & possible Writhe'},Vampires:{accept:'lose max hp & replace Strikes with Bites',give:'give Blood Vial & replace Strikes with Bites'},
 Designer:{},Duplicator:{pray:'choose duplicate card'},'Knowing Skull':{'a potion':'pay hp & gain random potion','90 gold':'pay hp & gain gold','a colorless card':'pay hp & gain random colorless card',leave:'exit'},"N'loth":{trade:"give offered relic & gain Nloth Gift"},'The Joust':{bet:'pay gold & chance win gold | otherwise no payout'},
 Falling:{lose:'remove offered card'},MindBloom:{'i am war':'start combat > win rare relic & win gold','i am awake':'upgrade all cards & gain Mark of the Bloom','i am rich':'gain gold & add two Normality','i am healthy':'heal & add Doubt'},'The Moai Head':{jump:'lose max hp & heal',offer:'give Golden Idol & gain gold'},'Mysterious Sphere':{open:'start combat > win gold & win rare relic',fight:'start combat > win gold & win rare relic'},SecretPortal:{enter:'skip route to boss'},SensoryStone:{recall:'next choice colorless card offers'},'Tomb of Lord Red Mask':{don:'gain gold',pay:'lose all gold & gain Red Mask'},'Winding Halls':{embrace:'lose hp & gain Madness',retrace:'heal & add Writhe',press:'lose max hp'}
};
export const eventIds=Object.keys(registry);
const ordered=new Map(eventIds.map(id=>[id,Object.entries(registry[id]).sort((a,b)=>b[0].length-a[0].length)]));
const simple=[
  [/^pay (\d+) gold$/i,'cost:gold',50],[/^lose (\d+) hp$/i,'cost:hp',10],
  [/^lose (\d+) max hp$/i,'cost:max hp',10],[/^take (\d+) damage$/i,'damage:self',10],
  [/^heal (\d+) hp$/i,'heal:hp',10],[/^gain (\d+) max hp$/i,'gain:max hp',10],
  [/^gain (\d+) gold$/i,'gain:gold',50]
];

// Input is already audited through publicEvent(). Share private-slot guards across buttons.
export function eventOptions(event,obs,ascension,codec){
  const n=new Proxy(event.n??[],{get(list,key){
    if(typeof key==='string'&&/^\d+$/.test(key)&&!Number.isFinite(list[key]))throw Error('unknown field');
    return list[key];
  }});
  return {publicView:{...event,n},obs:{hp:obs.hp,max_hp:obs.max_hp,gold:obs.gold},ascension,codec};
}

export function optionFeatures(event,i,obs,ascension,codec,binding=eventOptions(event,obs,ascension,codec)){
  const label=event.options[i]?.label??'',low=label.toLowerCase();
  const text=binding.codec?value=>binding.codec.publicText(value):rules;
  const desc=ordered.get(event.id)?.find(([prefix])=>low.startsWith(prefix))?.[1];
  const fs=['event:'+event.id,'stage:'+event.stage,'option:'+low.replace(/\d+/g,'#'),...text(label)];
  if(desc){
    let condition='immediate';
    for(const clause of desc.split(/\s+([&>|])\s+/)){
      if(clause==='>'){condition='after';continue}
      if(clause==='|'){condition='alternative';continue}
      if(clause==='&')continue;
      fs.push('effect:'+clause,condition+':'+clause,...text(clause));
    }
  }
  let quote='';
  if(event.id!=='Dead Adventurer'||low.startsWith('search')){
    try{quote=eventOutcome(binding.publicView,label,binding.obs,binding.ascension)}
    catch{/* unknown fields are not zero */}
  }
  fs.push(...text(quote));
  // Only unconditional, exact quotes are treated as immediate costs/gains.
  for(const clause of quote.split('.'))for(const [pattern,key,scale] of simple){
    const match=clause.trim().match(pattern);if(match)fs.push([key,+match[1],scale]);
  }
  if(!desc&&!quote)fs.push('preview:unverified');
  if(event.id==='Scrap Ooze'&&low.startsWith('reach')){
    fs.push(['cost:hp',event.n[0],10],['chance:relic',event.n[1],100]);
  }
  if(event.id==='Dead Adventurer'&&low.startsWith('search'))fs.push(['chance:ambush',event.n[0],100]);
  if(event.id==='The Joust'&&low.startsWith('bet on')){
    const favorite=low.includes('murderer');
    fs.push(['cost:gold',50,50],['chance:payout',favorite?70:30,100],['conditional:gold',favorite?100:250,50]);
  }
  if(event.id==='Match and Keep!')fs.push('flip position:'+event.board?.[i]);
  return fs;
}
