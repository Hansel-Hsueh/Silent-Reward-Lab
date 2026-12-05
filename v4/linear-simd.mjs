import bytes from './linear-simd-bytes.mjs';

function init(){
  try{
    const module=new WebAssembly.Module(Uint8Array.from(atob(bytes),c=>c.charCodeAt(0)));
    return new WebAssembly.Instance(module).exports;
  }catch{return null} // Browsers/runtimes without SIMD keep the exact JS path.
}
const kernel=init();
export const simdAvailable=!!kernel;
// Avoid crossing the JS/WASM boundary for tiny matrices (including the logits).
export const useSIMD=(count,k,n)=>simdAvailable&&count>=4&&count*k*n>=8192;

const start=kernel?Math.ceil(+kernel.__heap_base/8):0;
let f64,f32;
function workspace(end){
  const {memory}=kernel;
  if(end*8>memory.buffer.byteLength)memory.grow(Math.ceil((end*8-memory.buffer.byteLength)/65536));
  if(f64?.buffer!==memory.buffer){
    f64=new Float64Array(memory.buffer);f32=new Float32Array(memory.buffer);
  }
}
function gather(to,from,refs,xs,count,width){
  let first=refs[xs],i=1;
  for(;i<count&&refs[xs+i]===first+i*width;i++);
  if(i===count)f64.set(from.subarray(first,first+count*width),to);
  else for(let j=0;j<count;j++){
    const x=refs[xs+j];f64.set(from.subarray(x,x+width),to+j*width);
  }
}
function scatter(to,from,refs,xs,count,width){
  let first=refs[xs],i=1;
  for(;i<count&&refs[xs+i]===first+i*width;i++);
  if(i===count)to.set(f64.subarray(from,from+count*width),first);
  else for(let j=0;j<count;j++)to.set(f64.subarray(from+j*width,from+(j+1)*width),refs[xs+j]);
}

export function forwardSIMD(v,w,refs,xs,count,p,k,n,dest){
  const y=start+count*k,weights=y+count*n,pack=weights+Math.ceil(k*n/2);
  workspace(pack+4*k);
  gather(start,v,refs,xs,count,k);
  f32.set(w.subarray(p,p+k*n),2*weights);
  kernel.linear_forward(8*start,8*weights,8*y,8*pack,count,k,n);
  v.set(f64.subarray(y,y+count*n),dest);
}
export function reverseSIMD(g,v,w,refs,target,xs,count,p,k,n,y){
  const z=start+count*k,weights=z+count*n,dw=weights+Math.ceil(k*n/2),dx=dw+k*n;
  workspace(dx+count*k);
  gather(start,v,refs,xs,count,k);
  gather(dx,g,refs,xs,count,k);
  f32.set(w.subarray(p,p+k*n),2*weights);
  f64.set(g.subarray(y,y+count*n),z);
  f64.set(target.subarray(p,p+k*n),dw);
  kernel.linear_reverse(8*start,8*weights,8*z,8*dx,8*dw,count,k,n);
  scatter(g,dx,refs,xs,count,k);
  target.set(f64.subarray(dw,dw+k*n),p);
}
