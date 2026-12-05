import {rng} from '../policy.mjs';
import {Frame,inputBank,queryInput,duplicate,logitsBuffer,result} from './kernel.mjs';
import {layout2} from './shape.mjs';

export function create2(shape,seed=41){
  const L=layout2(shape),{d,h,e}=L,{ff,slots}=L.shape,rand=rng(seed),w=new Float32Array(L.size);
  const fill=(p,n,fan)=>{
    const scale=Math.sqrt(3/fan);
    for(let i=p;i<p+n;i++)w[i]=(2*rand()-1)*scale;
  };
  fill(0,L.obj,1);
  for(const p of [L.obj,L.act,L.role])fill(p,d*e,e);
  w.fill(.8,L.walk,L.fly+d);fill(L.slots,slots*d,1);
  for(const block of L.blocks){
    for(const side of [block.read,block.write])for(const p of Object.values(side))fill(p,d*d,d);
    fill(block.up,ff*d,d);fill(block.down,d*ff,ff);
  }
  fill(L.value,d,d);
  for(const branch of L.branches){
    w.fill(1,branch.bind,branch.bind+d);
    for(const [i,layer] of branch.layers.entries()){
      const fan=i?h:d;fill(layer.q,fan*h,fan);fill(layer.kv,d*h,d);
    }
    fill(branch.out,h,h);
  }
  return {L,w};
}

function cross(frame,queries,nq,source,ns,weights,d,heads){
  const keys=frame.linearBatch(source,ns,weights.k,d,d);
  const values=frame.linearBatch(source,ns,weights.v,d,d);
  const q=frame.linearBatch(queries,nq,weights.q,d,d),reads=frame.list(nq);
  for(let i=0;i<nq;i++){
    const read=frame.attention(frame.refs[q+i],keys,values,ns,d,heads);
    frame.refs[reads+i]=read;
  }
  const projected=frame.linearBatch(reads,nq,weights.o,d,d);
  return frame.pairBatch(queries,projected,nq,d);
}

export function forwardLatentFrame(model,x,frame,keep=false,cache,pruneForced=false){
  const {w,L}=model,{d,h,shape}=L,{slots,heads,ff,branchHeads}=shape;
  const n=x.objects.length,count=x.actions.length;
  frame.reset(w,keep);
  const forced=pruneForced&&count===1;
  let objects=inputBank(frame,L,x,cache),summaries=frame.list(slots);
  for(let i=0;i<slots;i++)frame.refs[summaries+i]=frame.parameter(L.slots+i*d,d);
  // N objects -> S independent summaries -> N contextual objects.
  for(const block of L.blocks){
    summaries=cross(frame,summaries,slots,objects,n,block.read,d,heads);
    // All source objects influence the summaries above. Only in the LAST
    // block, with no policy consumer, is the global object's write/FFN enough.
    const outputs=forced&&block===L.blocks.at(-1)?1:n;
    const contextual=cross(frame,objects,outputs,summaries,slots,block.write,d,heads);
    const hidden=frame.linearBatch(contextual,outputs,block.up,d,ff,true);
    const down=frame.linearBatch(hidden,outputs,block.down,ff,d);
    objects=frame.pairBatch(contextual,down,outputs,d);
  }
  const value=frame.linear(frame.refs[objects],L.value,d,1);
  if(forced)return frame.forcedOutput(value,L.bias,x.actions[0].row);
  const branch=L.branches[+(x.branch==='combat')];
  const unique=frame.list(count);let actions=frame.list(count),nq=0;
  for(let i=0;i<count;i++){
    const prior=keep?-1:duplicate(x,i);
    if(prior>=0)frame.refs[unique+i]=frame.refs[unique+prior];
    else{
      const input=queryInput(frame,L,x.actions[i],objects,branch.bind,cache);
      frame.refs[unique+i]=nq;frame.refs[actions+nq++]=input;
    }
  }
  let width=d;
  for(const layer of branch.layers){
    const bank=frame.linearBatch(objects,n,layer.kv,d,h);
    const queries=frame.linearBatch(actions,nq,layer.q,width,h),reads=frame.list(nq);
    for(let i=0;i<nq;i++){
      const read=frame.attention(frame.refs[queries+i],bank,bank,n,h,branchHeads);
      frame.refs[reads+i]=read;
    }
    actions=frame.pairBatch(queries,reads,nq,h);width=h;
  }
  const scores=frame.linearBatch(actions,nq,branch.out,h,1);
  logitsBuffer(frame,count);
  for(let i=0;i<count;i++)frame.logits[i]=frame.refs[scores+frame.refs[unique+i]];
  frame.output(count,value,L.bias);
  return frame;
}
export function forward2(model,x,g=null){return result(forwardLatentFrame(model,x,new Frame(),!!g),g)}
