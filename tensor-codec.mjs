// Shared portable checkpoint format: base64 of little-endian Float32 bytes.
const little=new Uint8Array(new Uint32Array([1]).buffer)[0]===1;
const CHUNK=16384;
const invalid=()=>Error('无效张量');
export function toBlob(values){
  let bytes;
  if(little)bytes=new Uint8Array(values.buffer,values.byteOffset,values.byteLength);
  else{
    bytes=new Uint8Array(values.byteLength);
    const data=new DataView(bytes.buffer);
    for(let i=0;i<values.length;i++)data.setFloat32(i*4,values[i],true);
  }
  let text='';
  for(let i=0;i<bytes.length;i+=CHUNK)text+=String.fromCharCode(...bytes.subarray(i,i+CHUNK));
  return btoa(text);
}
export function readBlob(blob,out,variance=false){
  const n=out.byteLength;
  if(typeof blob!=='string'||blob.length!==4*Math.ceil(n/3))throw Error('检查点张量长度不符');
  let text;
  try{text=atob(blob)}catch{throw invalid()}
  if(text.length!==n)throw invalid();
  const bytes=little?new Uint8Array(out.buffer,out.byteOffset,n):new Uint8Array(n);
  for(let i=0;i<n;i++)bytes[i]=text.charCodeAt(i);
  if(!little){
    const data=new DataView(bytes.buffer);
    for(let i=0;i<out.length;i++)out[i]=data.getFloat32(i*4,true);
  }
  for(let i=0;i<out.length;i++){
    const value=out[i];
    if(!Number.isFinite(value)||Math.abs(value)>1e8||variance&&value<0)throw Error('无效浮点参数');
  }
  return out;
}
