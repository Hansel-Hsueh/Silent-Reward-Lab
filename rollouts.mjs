// Pure episode/block kernels shared by both workbenches and their simulation workers.

import {rollout} from './v4/train.mjs';
import {layout as layout1} from './v4/model.mjs';
import {layout2} from './v4/shape.mjs';
import {SEED_STRIDE} from './v4/progress.mjs';

export const engineIndex=()=>1;

export function clearBlock(gradient,dirty,spec){
  if(!gradient)return;
  if(!dirty){gradient.fill(0);return}
  const {bins,width}=spec;
  for(let b=0;b<bins;b++)if(dirty[b]){
    const p=b*width;gradient.fill(0,p,p+width);dirty[b]=0;
  }
  gradient.fill(0,bins*width);
}
export function playBlock(call,job,start,count,gradient,dirty){
  const {mode,w,options,seq,sparse}=job,rows=[];
  const train=mode==='train';
  clearBlock(gradient,dirty,sparse);
  const L=options.shape?layout2(options.shape):layout1(options.d),model={w,L};
  for(let i=start;i<start+count;i++){
    const seed=train?1+2*(seq+i):options.seed+SEED_STRIDE*i;
    rows.push(rollout(call,model,options.settings,seed,{
      train,gradient,dirty,record:!train&&i===0,measure:options.measure,frameBytes:options.frameBytes,simd:options.simd
    }));
  }
  return rows;
}
export function addBlock(sum,part,first,sumMask,partMask,spec){
  if(!partMask){
    if(first)sum.set(part);
    else for(let i=0;i<sum.length;i++)sum[i]+=part[i];
    return;
  }
  const {bins,width}=spec;
  if(first)clearBlock(sum,sumMask,spec);
  for(let b=0;b<bins;b++)if(partMask[b]){
    const offset=b*width;sumMask[b]=1;
    if(first)for(let i=offset;i<offset+width;i++)sum[i]=part[i];
    else for(let i=offset;i<offset+width;i++)sum[i]+=part[i];
  }
  if(first)sum.set(part.subarray(bins*width),bins*width);
  else for(let i=bins*width;i<sum.length;i++)sum[i]+=part[i];
}
export function runLocal(call,job,count,stride,onDone){
  const training=job.mode==='train',sum=training?new Float64Array(job.w.length):null;
  const part=training&&count>stride?new Float64Array(sum.length):sum,rows=[];
  const sumMask=training&&job.sparse?new Uint8Array(job.sparse.bins):null;
  const mask=sumMask&&part!==sum?new Uint8Array(sumMask.length):sumMask;
  for(let i=0;i<count;i+=stride){
    const n=Math.min(stride,count-i);
    rows.push(...playBlock(call,job,i,n,part,mask));
    if(training&&part!==sum)addBlock(sum,part,i===0,sumMask,mask,job.sparse);
    onDone?.(i,n);
  }
  return {rows,gradient:sum,workers:1};
}
