// Sparse public features: named numeric quantities keep their presence bit.
import {CARD_TEXT,RELIC_TEXT,POTION_TEXT} from '../sim-public/catalog.mjs';
import {RingCache} from './cache.mjs';

export const DEFAULT_BINS=2048;
const EMPTY=Object.freeze({});
const terms=/poison|block|energy|weak(?:en)?|vulnerable|strength|dexterity|hit|damage|draw|discard|exhaust|retain|heal|hp|gold|upgrade|remove|transform|copy|random|all enemies|every enemy|next turn|each turn|attack|skill|power|when(?:ever)?|instead|lose|gain|double|triple/gi;
const flagsList=['innate','exhaust','retain','ethereal','bottled'];
const normalTemplate=Object.create(null),upTemplate=Object.create(null);
for(const [id,text] of Object.entries(CARD_TEXT)){
  normalTemplate[id]=text.replace(/\[([^|\]]*)\|([^\]]*)\]/g,'$2');
  upTemplate[id]=text.replace(/\[([^|\]]*)\|([^\]]*)\]/g,'$1');
}

export function rules(text=''){
  const result=[];let order=0;
  for(const sentence of text.split(/[.;]/)){
    const part=sentence.trim();
    if(!part)continue;
    result.push(`clause:${order}:${part.toLowerCase().replace(/\d+/g,'#')}`);
    for(const word of part.match(terms)??[]){
      const concept=word.toLowerCase();
      result.push('concept:'+concept,`op:${order}:${concept}`);
    }
    let index=0;
    for(const match of part.matchAll(/\d+/g))result.push([`arg:${order}:${index++}`,+match[0],5]);
    order++;
  }
  return result;
}

function cardEffects(text){
  const result=[];
  for(const [index,clause] of text.split(/[.;]/).entries()){
    const part=clause.trim().toLowerCase();
    let match,op,property,target,value;
    if((match=part.match(/^apply (\d+) (poison|weak|vulnerable)$/))){
      [op,property,target,value]=['add',match[2],'enemy',+match[1]];
    }else if((match=part.match(/^(double|triple) the enemy's poison$/))){
      [op,property,target,value]=['multiply','poison','enemy',match[1]==='double'?2:3];
    }else if((match=part.match(/^hit for (\d+)$/))){
      [op,property,target,value]=['attack','damage','enemy',+match[1]];
    }else if((match=part.match(/^(draw|discard) (\d+) cards?$/))){
      [op,property,target,value]=[match[1],'cards','self',+match[2]];
    }else if((match=part.match(/^gain (\d+) block$/))){
      [op,property,target,value]=['add','block','self',+match[1]];
    }else continue;
    result.push(`concept:${property}`,`operation:${op}`,`recipient:${target}`,
      `step:${index}:${op}:${property}`,[`${op}:${property}`,value,4]);
  }
  return result;
}

// For sorting only: retain the old lexical row order for bit-exact reduction.
// This signature is built once per cached card variant, not used as the grouping key.
function describe(packed){
  let hash=2166136261;
  for(let i=0;i<packed.length;i+=2){
    hash=Math.imul(hash^packed[i],16777619);
    hash=Math.imul(hash^(packed[i+1]*65536|0),16777619);
  }
  return {row:packed,hash:hash>>>0,sort:packed.toString()};
}
export function sameRow(a,b){
  if(a===b)return true;
  if(a.length!==b.length)return false;
  for(let i=0;i<a.length;i++)if(a[i]!==b[i])return false;
  return true;
}

// One codec is bound to a catalogue and bucket count. No shared mutable selector.
export class FeatureCodec {
  constructor(catalog=EMPTY,bins=DEFAULT_BINS){
    this.catalog=catalog;
    this.bins=bins;
    this.hashes=new RingCache(4096);
    this.cards=new RingCache(1024);
    this.effects=new RingCache(1024);
    this.potions=new RingCache(256);
    this.relics=new RingCache(512);
    this.staticRules=new RingCache(512);
    this.text=new RingCache(512);
    this.rows=new RingCache(256);
    this.roles=new RingCache(512);
    this.actions=new RingCache(512);
    this.buttons=new RingCache(256);
  }
  id(key){
    const known=this.hashes.get(key);
    if(known!==undefined)return known;
    let hash=2166136261;
    for(let i=0;i<key.length;i++)hash=Math.imul(hash^key.charCodeAt(i),16777619);
    return this.hashes.set(key,(hash>>>0)%this.bins);
  }
  pack(features){
    const result=[];
    for(const feature of features){
      if(feature==null||feature===false)continue;
      if(typeof feature==='string'){
        result.push(this.id(feature),1);
        continue;
      }
      const [name,value,unit=1]=feature;
      if(!Number.isFinite(value))continue;
      result.push(this.id('known:'+name),1);
      if(value!==0)result.push(this.id('#'+name),Math.sign(value)*Math.log1p(Math.abs(value/unit)));
    }
    return result;
  }
  finish(prefix,suffix){
    if(suffix)for(let i=0;i<suffix.length;i++)prefix.push(suffix[i]);
    const scale=1/Math.sqrt(Math.max(1,prefix.length/2));
    for(let i=1;i<prefix.length;i+=2)prefix[i]*=scale;
    return prefix;
  }
  row(...features){return this.finish(this.pack(features))}
  single(name){return this.rows.get(name)??this.rows.set(name,this.row(name))}
  role(kind,arg){
    const name='role:'+kind;
    if(arg==null||arg===false)return this.single(name);
    // All encoder roles take at most one public enum or [field, value, unit].
    const key=typeof arg==='string'?`${kind}|s:${arg}`:`${kind}|n:${arg[0]}:${arg[1]}:${arg[2]??1}`;
    return this.roles.get(key)??this.roles.set(key,this.row(name,arg));
  }
  action(args,label,preview){
    const type=args[0];
    if(!preview&&args.length===1){
      if(label===null)return this.single(type);
      const key=type+'|button:'+label;
      return this.actions.get(key)??this.actions.set(key,this.row(type,...this.button(label)));
    }
    if(!preview&&label===null&&type==='action:play_card'&&args.length===2){
      const key=type+'|energy:'+args[1][1];
      return this.actions.get(key)??this.actions.set(key,this.row(...args));
    }
    return label===null?this.row(...args):this.row(...args,...this.button(label));
  }
  publicText(text){return this.text.get(text)??this.text.set(text,rules(text))}
  button(label){
    return this.buttons.get(label)??this.buttons.set(label,[
      'button:'+label.replace(/\d+/g,'#'),...this.publicText(label)
    ]);
  }
  card(card,flags=EMPTY){
    if(typeof card==='string')card={id:card};
    const id=card?.id??'?',entry=this.catalog.cards?.[id]??EMPTY,up=!!card?.upgraded;
    const upgraded=up?entry.up??EMPTY:EMPTY,publicFlags=card?.public_flags??EMPTY;
    // Preserve explicit null and false in the original override precedence.
    const base=(key)=>Object.hasOwn(upgraded,key)?upgraded[key]:entry[key];
    const flag=(key)=>Object.hasOwn(flags,key)?flags[key]:Object.hasOwn(publicFlags,key)?publicFlags[key]:base(key);
    const damage=card?.base_damage??card?.damage??base('damage');
    const block=card?.base_block??card?.block??base('block');
    const magic=card?.base_magic??card?.magic??base('magic');
    const type=card?.card_type??base('type'),rarity=card?.rarity??base('rarity'),target=flag('target');
    const cost=flag('cost_now')??card?.cost??base('cost'),baseCost=flag('base_cost')??base('cost');
    const upgrades=flag('times_upgraded')>1?flag('times_upgraded'):null;
    let bits=0;
    for(let i=0;i<flagsList.length;i++)if(flag(flagsList[i]))bits|=1<<i;
    // Stable primitive keys on audited fields only. IDs/enum strings are escaped by a length prefix.
    const ruleKey=`${id.length}:${id}|${+up}|${damage}|${block}|${magic}`;
    const key=`${ruleKey}|${type?.length}:${type}|${target?.length}:${target}|${rarity?.length}:${rarity}`+
      `|${bits}|${cost}|${baseCost}|${upgrades}`;
    const prior=this.cards.get(key);
    if(prior)return prior;
    let effects=this.effects.get(ruleKey);
    if(!effects){
      const text=((up?upTemplate:normalTemplate)[id]??'').replace(/\{([DBM])\}/g,(_,kind)=>{
        return (kind==='D'?damage:kind==='B'?block:magic)??'?';
      });
      effects=this.effects.set(ruleKey,this.pack([...cardEffects(text),...rules(text)]));
    }
    const prefix=this.pack(['card:'+id,'type:'+type,'target:'+target,'rarity:'+rarity,up&&'upgraded',
      ...flagsList.filter((_,i)=>bits&(1<<i)),['cost',cost,3],['base cost',baseCost,3],
      ['damage',damage,10],['block',block,8],['magic',magic,5],['extra upgrades',upgrades]]);
    return this.cards.set(key,describe(this.finish(prefix,effects)));
  }
  potion(id){
    const prior=this.potions.get(id);
    if(prior)return prior;
    const entry=this.catalog.potions?.[id];
    const text=(POTION_TEXT[id]??'').replace('{P}',String(entry?.potency??'?'));
    return this.potions.set(id,this.row('potion:'+id,entry?.target&&'targets enemy',
      ['base potency',entry?.potency,10],...rules(text)));
  }
  relic(id,state){
    const counter=state?.counter>=0?state.counter:null;
    const key=`${id.length}:${id}|${counter}|${+!!state?.used_up}`;
    const prior=this.relics.get(key);
    if(prior)return prior;
    const rule=this.staticRules.get(id)??this.staticRules.set(id,this.pack(rules(RELIC_TEXT[id])));
    return this.relics.set(key,this.finish(this.pack([
      'relic:'+id,['counter',counter,3],state?.used_up&&'spent'
    ]),rule));
  }
}

// Small, explicit helpers for regression fixtures.
const defaultCodec=new FeatureCodec();
export const row=(...features)=>defaultCodec.row(...features);
export const cardRow=(card,flags,catalog)=>new FeatureCodec(catalog).card(card,flags).row;
export function powers(list=[]){
  return list.flatMap(power=>['concept:'+String(power.id).toLowerCase(),['stacks:'+power.id,power.amount,4]]);
}
