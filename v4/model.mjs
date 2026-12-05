// Original v4.1 topology and tensor layout, evaluated in the shared flat kernel.
import {rng} from '../policy.mjs';
import {Frame,inputBank,queryInput,duplicate,logitsBuffer,result} from './kernel.mjs';

import {legacy,parameterLayout} from './checkpoint-schema.mjs';

export const {id:MODEL,bins:BINS,e:E}=legacy;
export function layout(d=64){
  if(!legacy.widths.includes(d))throw Error(`v4 d_model 必须是 ${legacy.widths.join(' 或 ')}`);
  const h=d/2;
  return {d,h,...parameterLayout(legacy.layout,{d,h,bins:BINS,e:E})};
}
export function create(d=64,seed=41){
  const L=layout(d),rand=rng(seed);
  const w=Float32Array.from({length:L.size},()=> (rand()*2-1)*.28);
  w.fill(.8,L.walk,L.fly+d);w[L.bias]=0;
  return {L,w};
}
export function forwardLegacyFrame(model,x,frame,keep=false,cache,pruneForced=false){
  const {w,L}=model,{d,h}=L,H=L.heads[+(x.branch==='combat')],n=x.objects.length;
  frame.reset(w,keep);
  const mem=inputBank(frame,L,x,cache),query=frame.gate(frame.refs[mem],L.query,d);
  const ctx=frame.attention(query,mem,mem,n,d,1,true),scene=frame.pair(ctx,frame.refs[mem],d);
  if(pruneForced&&x.actions.length===1){
    return frame.forcedOutput(frame.linear(scene,L.value,d,1),L.bias,x.actions[0].row);
  }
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
