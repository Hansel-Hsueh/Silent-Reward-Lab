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
  const projected=frame.linearBatch(reads,nq,weights.o,d,d),out=frame.list(nq);
  for(let i=0;i<nq;i++){
    const updated=frame.pair(frame.refs[queries+i],frame.refs[projected+i],d);
    frame.refs[out+i]=updated;
  }
  return out;
}

export function forwardLatentFrame(model,x,frame,keep=false,cache){
  const {w,L}=model,{d,h,shape}=L,{slots,heads,ff,branchHeads}=shape;
  const n=x.objects.length,count=x.actions.length;
  frame.reset(w,keep);
  let objects=inputBank(frame,L,x,cache),summaries=frame.list(slots);
  for(let i=0;i<slots;i++)frame.refs[summaries+i]=frame.parameter(L.slots+i*d,d);
  // N objects -> S independent summaries -> N contextual objects.
  for(const block of L.blocks){
    summaries=cross(frame,summaries,slots,objects,n,block.read,d,heads);
    const contextual=cross(frame,objects,n,summaries,slots,block.write,d,heads);
    const up=frame.linearBatch(contextual,n,block.up,d,ff),hidden=frame.list(n);
    for(let i=0;i<n;i++){
      const act=frame.one(frame.refs[up+i],ff);frame.refs[hidden+i]=act;
    }
    const down=frame.linearBatch(hidden,n,block.down,ff,d);
    objects=frame.list(n);
    for(let i=0;i<n;i++){
      const updated=frame.pair(frame.refs[contextual+i],frame.refs[down+i],d);
      frame.refs[objects+i]=updated;
    }
  }
  const value=frame.linear(frame.refs[objects],L.value,d,1),branch=L.branches[+(x.branch==='combat')];
  const unique=frame.list(count);let actions=frame.list(count);
  for(let i=0;i<count;i++){
    const prior=keep?-1:duplicate(x,i);frame.refs[unique+i]=prior;
    const input=prior<0?queryInput(frame,L,x.actions[i],objects,branch.bind,cache):frame.refs[actions+prior];
    frame.refs[actions+i]=input;
  }
  let width=d;
  for(const layer of branch.layers){
    const bank=frame.linearBatch(objects,n,layer.kv,d,h),next=frame.list(count);
    for(let i=0;i<count;i++){
      const prior=frame.refs[unique+i];
      if(prior>=0){frame.refs[next+i]=frame.refs[next+prior];continue}
      const q=frame.linear(frame.refs[actions+i],layer.q,width,h);
      const read=frame.attention(q,bank,bank,n,h,branchHeads);
      const readout=frame.pair(q,read,h);frame.refs[next+i]=readout;
    }
    actions=next;width=h;
  }
  logitsBuffer(frame,count);
  for(let i=0;i<count;i++){
    const prior=frame.refs[unique+i];
    frame.logits[i]=prior<0?frame.linear(frame.refs[actions+i],branch.out,h,1):frame.logits[prior];
  }
  frame.output(count,value,L.bias);
  return frame;
}
export function forward2(model,x,g=null){return result(forwardLatentFrame(model,x,new Frame(),!!g),g)}
