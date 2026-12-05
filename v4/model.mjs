// Original v4.1 topology and tensor layout, evaluated in the shared flat kernel.
import {rng} from '../policy.mjs';
import {Frame,inputBank,queryInput,duplicate,logitsBuffer,result} from './kernel.mjs';

export const MODEL='silent-v4/object-ac.1',BINS=2048,E=16;
export function layout(d=64){
  if(![32,64].includes(d))throw Error('v4 d_model 必须是 32 或 64');
  const h=d/2,L={d,h,size:0};
  const take=n=>{const at=L.size;L.size+=n;return at};
  L.table=take(BINS*E);L.obj=take(d*E);L.act=take(d*E);L.role=take(d*E);
  L.walk=take(d);L.fly=take(d);L.query=take(d);L.context=take(d);L.value=take(d);L.bias=take(1);
  L.heads=Array.from({length:2},()=>({q:take(h*d),kv:take(h*d),out:take(h),bind:take(d)}));
  return L;
}
export function create(d=64,seed=41){
  const L=layout(d),rand=rng(seed);
  const w=Float32Array.from({length:L.size},()=> (rand()*2-1)*.28);
  w.fill(.8,L.walk,L.fly+d);w[L.bias]=0;
  return {L,w};
}
export function forwardLegacyFrame(model,x,frame,keep=false,cache){
  const {w,L}=model,{d,h}=L,H=L.heads[+(x.branch==='combat')],n=x.objects.length;
  frame.reset(w,keep);
  const mem=inputBank(frame,L,x,cache),query=frame.gate(frame.refs[mem],L.query,d);
  const ctx=frame.attention(query,mem,mem,n,d,1,true),scene=frame.pair(ctx,frame.refs[mem],d);
  const broadcast=frame.gate(ctx,L.context,d),objects=frame.list(n),bank=frame.list(n);
  for(let i=0;i<n;i++){
    const out=frame.pair(frame.refs[mem+i],broadcast,d);frame.refs[objects+i]=out;
  }
  for(let i=0;i<n;i++)frame.refs[bank+i]=frame.linear(frame.refs[objects+i],H.kv,d,h);
  const value=frame.linear(scene,L.value,d,1),count=x.actions.length;
  logitsBuffer(frame,count);
  for(let i=0;i<count;i++){
    const prior=keep?-1:duplicate(x,i);
    if(prior>=0){frame.logits[i]=frame.logits[prior];continue}
    const input=queryInput(frame,L,x.actions[i],objects,H.bind,cache);
    const q=frame.linear(input,H.q,d,h),read=frame.attention(q,bank,bank,n,h,1,true);
    frame.logits[i]=frame.linear(frame.pair(q,read,h),H.out,h,1);
  }
  frame.output(count,value,L.bias);
  return frame;
}
export function forward(model,x,g=null){return result(forwardLegacyFrame(model,x,new Frame(),!!g),g)}
