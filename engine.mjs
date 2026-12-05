const enc=new TextEncoder(),dec=new TextDecoder();
const STEP_CMDS=Array.from({length:64},(_,i)=>enc.encode(`{"cmd":"step","index":${i}}`));
export async function engine(bytesOrModule){
  const inst=bytesOrModule instanceof WebAssembly.Module
    ? await WebAssembly.instantiate(bytesOrModule,{})
    : (await WebAssembly.instantiate(bytesOrModule,{})).instance;
  const e=inst.exports;
  const SMALL=256,smallPtr=e.alloc(SMALL);
  return cmd=>{
    let b;
    if(cmd.cmd==='step'&&cmd.index>=0&&cmd.index<STEP_CMDS.length)b=STEP_CMDS[cmd.index];
    else b=enc.encode(JSON.stringify(cmd));
    let p=smallPtr,tmp=false;
    if(b.length>SMALL){p=e.alloc(b.length);tmp=true}
    new Uint8Array(e.memory.buffer,p,b.length).set(b);
    const n=e.call(p,b.length);
    if(tmp)e.dealloc(p,b.length);
    const v=JSON.parse(dec.decode(new Uint8Array(e.memory.buffer,e.out_ptr(),n)));
    if(v.error)throw Error(v.error);
    return v;
  };
}
