import bytes from './linear-simd-bytes.mjs';

function compile(){
  try{return new WebAssembly.Module(Uint8Array.from(atob(bytes),c=>c.charCodeAt(0)))}
  catch{return null} // Browsers/runtimes without SIMD keep the exact JS path.
}
const module=compile();
function instantiate(){
  try{return new WebAssembly.Instance(module).exports}
  catch{return null}
}
const forward=module&&instantiate();
export const simdAvailable=!!forward;
const canPack=(k,n)=>n%8===0&&k*n>=1024;
export const useSIMD=(count,k,n,frozen=false)=>simdAvailable&&
  (count>=4&&count*k*n>=8192||frozen&&count>0&&canPack(k,n));

function reserve(kernel,end){
  const memory=kernel.memory;
  if(end>memory.buffer.byteLength)memory.grow(Math.ceil((end-memory.buffer.byteLength)/65536));
  return memory.buffer;
}

const start=forward?Math.ceil(+forward.__heap_base/8):0;
let f64,f32;
export function forwardSIMD(v,w,refs,xs,count,p,k,n,dest,arena){
  // The rollout is synchronous: its frame scratch is idle while forwarding.
  // Outside a frozen rollout (e.g. finite differences), read current weights.
  const panel=arena?.panel(p,k,n)??0;
  const kernel=arena?.kernel??forward,xsAt=arena?arena.vp/8:start;
  const y=xsAt+count*k,after=y+count*n;
  const wp=arena?arena.wp+4*p:8*after,pack=arena?after:after+Math.ceil(k*n/2);
  const buffer=reserve(kernel,8*(panel?after:pack+4*k));
  if(f64?.buffer!==buffer){
    f64=new Float64Array(buffer);f32=new Float32Array(buffer);
  }
  const first=refs[xs];
  let i=1;
  while(i<count&&refs[xs+i]===first+i*k)i++;
  if(i===count)f64.set(v.subarray(first,first+count*k),xsAt);
  else for(let j=0;j<count;j++){
    const x=refs[xs+j];f64.set(v.subarray(x,x+k),xsAt+j*k);
  }
  if(!arena)f32.set(w.subarray(p,p+k*n),wp/4);
  if(panel)kernel.forward_panel8(8*xsAt,panel,8*y,count,k,n);
  else kernel.linear_forward(8*xsAt,wp,8*y,8*pack,count,k,n);
  v.set(f64.subarray(y,y+count*n),dest);
}

// A frozen rollout owns a separate WASM memory. Weights and dW stay in a
// protected prefix; gather buffers and reverse frame scratch share the suffix.
// The original JS interpreter still drives the tape; its non-projection ops and
// the SIMD projections update the SAME adjoints in their original order.
class GradientArena {
  constructor(){this.kernel=instantiate();this.busy=false;this.panels=new Map()}
  begin(w,target){
    this.size=w.length;
    this.wp=start*8;
    this.dp=this.wp+Math.ceil(w.length/2)*8;
    this.vp=this.dp+8*w.length;
    this.panels.clear();this.panelEnd=this.vp+2*1024*1024;
    const buffer=reserve(this.kernel,this.vp);
    new Float32Array(buffer,this.wp,w.length).set(w);
    new Float64Array(buffer,this.dp,w.length).set(target);
  }
  panel(p,k,n){
    if(!canPack(k,n))return 0;
    const hit=this.panels.get(p);
    if(hit)return hit.k===k&&hit.n===n?hit.at:0;
    const at=this.vp,end=at+8*k*n;
    if(end>this.panelEnd)return 0;
    reserve(this.kernel,end);
    this.kernel.pack_panel8(this.wp+4*p,at,k,n);
    this.vp=end;this.panels.set(p,{k,n,at});
    return at;
  }
  prepare(frame){
    const {used,refsUsed}=frame;
    this.gp=this.vp+8*used;
    this.rp=this.gp+8*used;
    const buffer=reserve(this.kernel,this.rp+4*refsUsed);
    this.w=new Float32Array(buffer,this.wp,this.size);
    this.dw=new Float64Array(buffer,this.dp,this.size);
    this.v=new Float64Array(buffer,this.vp,used);
    this.g=new Float64Array(buffer,this.gp,used);
    this.refs=new Int32Array(buffer,this.rp,refsUsed);
    this.v.set(frame.v.subarray(0,used));this.refs.set(frame.refs.subarray(0,refsUsed));
  }
  one(x,p,k,n,y){
    this.kernel.reverse_one(this.vp+8*x,this.wp+4*p,this.gp+8*y,this.gp+8*x,this.dp+8*p,k,n);
  }
  attention(y,q,keys,values,count,n,heads,ps,norm,legacy){
    this.kernel.attention_reverse(this.vp,this.gp,y,q,this.rp+4*keys,this.rp+4*values,count,n,heads,ps,norm,legacy);
  }
  batch(xs,p,k,n,y,count,disjoint){
    this.kernel.linear_reverse(this.vp,this.wp+4*p,this.gp+8*y,this.gp,this.dp+8*p,
      this.rp+4*xs,count,k,n,disjoint);
  }
}
let arena;
// Synchronous scope only; nested callers use their JS reverse path.
export function withGradientArena(enabled,w,target,fn){
  if(!enabled||!simdAvailable||arena?.busy||!(w instanceof Float32Array)||
    !(target instanceof Float64Array)||w.length!==target.length)return fn(null);
  arena??=new GradientArena();
  if(!arena.kernel)return fn(null);
  arena.busy=true;
  try{
    arena.begin(w,target);
    const result=fn(arena);
    target.set(new Float64Array(arena.kernel.memory.buffer,arena.dp,w.length));
    return result;
  }finally{arena.busy=false}
}
