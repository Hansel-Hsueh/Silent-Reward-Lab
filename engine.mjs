const enc=new TextEncoder(),dec=new TextDecoder();
const stepCommands=compact=>Array.from({length:64},(_,i)=>enc.encode(
  `{"cmd":"step","index":${i}${compact?',"public_delta":true':''}}`));
const STEP_CMDS=stepCommands(false),DELTA_STEPS=stepCommands(true);

function freezeSection(value){
  if(value&&typeof value==='object'){
    for(const child of Object.values(value))freezeSection(child);
    Object.freeze(value);
  }
  return value;
}

// Compact-capable engines may share immutable public map/deck sections across views.
// Pass {compact:false} for full wire replies and independent, mutable sections.
export async function engine(bytesOrModule,{compact=true}={}){
  const inst=bytesOrModule instanceof WebAssembly.Module
    ? await WebAssembly.instantiate(bytesOrModule,{})
    : (await WebAssembly.instantiate(bytesOrModule,{})).instance;
  const e=inst.exports;
  const SMALL=256,smallPtr=e.alloc(SMALL);
  const delta=compact&&typeof e.public_delta_v1==='function';
  let map,deck,deckFlags;
  return cmd=>{
    const step=cmd.cmd==='step',optIn=delta&&(step||cmd.cmd==='new_run');
    let b;
    if(step&&Number.isInteger(cmd.index)&&cmd.index>=0&&cmd.index<STEP_CMDS.length){
      b=(optIn?DELTA_STEPS:STEP_CMDS)[cmd.index];
    }else{
      const wire=optIn?{...cmd,public_delta:true}:
        Object.hasOwn(cmd,'public_delta')?{...cmd,public_delta:false}:cmd;
      b=enc.encode(JSON.stringify(wire));
    }
    let p=smallPtr,tmp=false;
    if(b.length>SMALL){p=e.alloc(b.length);tmp=true}
    new Uint8Array(e.memory.buffer,p,b.length).set(b);
    const n=e.call(p,b.length);
    if(tmp)e.dealloc(p,b.length);
    const v=JSON.parse(dec.decode(new Uint8Array(e.memory.buffer,e.out_ptr(),n)));
    if(v?.error)throw Error(v.error);
    if(optIn){
      const obs=v.obs;
      if(Object.hasOwn(obs,'map'))map=freezeSection(obs.map);
      else if(step&&map!==undefined)obs.map=map;
      else throw Error('public map delta without a baseline');
      if(Object.hasOwn(obs,'deck')&&Object.hasOwn(v,'deck_flags')){
        deck=freezeSection(obs.deck);
        deckFlags=freezeSection(v.deck_flags);
      }else if(step&&deck!==undefined&&!Object.hasOwn(obs,'deck')&&!Object.hasOwn(v,'deck_flags')){
        obs.deck=deck;
        v.deck_flags=deckFlags;
      }else throw Error('invalid public deck delta');
    }else if(v?.obs){
      map=deck=deckFlags=undefined;
    }
    return v;
  };
}
