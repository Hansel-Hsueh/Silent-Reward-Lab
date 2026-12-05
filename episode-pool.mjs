import {addBlock,engineIndex} from './rollouts.mjs';

export class LaneUnavailable extends Error {
 constructor(detail){super(detail);this.name='LaneUnavailable'}
}
function makeWorker(){
 return new Worker(new URL('./rollout-worker.mjs',import.meta.url),{type:'module',name:'silent-v4-rollout'});
}
class Lane {
 constructor(create){
  try{this.worker=create()}catch(e){throw new LaneUnavailable('创建子 Worker 失败：'+e.message)}
  this.modules=new Set();this.pending=null;this.error=null;this.online=false;
  this.worker.onmessage=({data})=>{
   if(data.online){this.online=true;clearTimeout(this.timer);return}
   const pending=this.pending;this.pending=null;
   if(data.error){
    const error=data.unavailable?new LaneUnavailable(data.error):Error(data.error);
    pending?.reject(error);
   }else pending?.resolve(data);
  };
  this.worker.onerror=e=>{
   e.preventDefault?.();
   const detail=e.message||'浏览器未提供错误详情';
   this.fail(new LaneUnavailable(`子 Worker ${this.online?'运行':'加载'}失败：${detail}（${e.filename||'rollout-worker.mjs'}）`));
  };
  this.worker.onmessageerror=()=>this.fail(new LaneUnavailable('无法读取子 Worker 消息'));
 }
 fail(error){
  clearTimeout(this.timer);this.error=error;
  this.pending?.reject(error);this.pending=null;
 }
 run(data,transfer){
  if(this.error)return Promise.reject(this.error);
  return new Promise((resolve,reject)=>{
   this.pending={resolve,reject};
   if(!this.online){
    this.timer=setTimeout(()=>this.fail(new LaneUnavailable('子 Worker 启动超时（rollout-worker.mjs）')),20000);
   }
   try{this.worker.postMessage(data,transfer)}
   catch(e){this.fail(new LaneUnavailable('向子 Worker 发送批次失败：'+e.message))}
  });
 }
 close(){this.fail(Error('并行 Worker 已关闭'));this.worker.terminate()}
}

export class EpisodePool {
 constructor(create=makeWorker){
  this.create=create;this.lanes=[];this.shared=null;this.sum=null;this.free=[];
 }
 trim(limit){
  while(this.lanes.length>limit)this.lanes.pop().close();
  if(!limit){this.shared=this.sum=this.sumMask=null;this.free=[]}
  else if(this.free.length>limit)this.free.length=limit;
 }
 snapshot(w){
  // Non-isolated pages remain parallel: clone weights once per lane/batch, not per block.
  if(typeof SharedArrayBuffer==='undefined')return w;
  if(this.shared?.length!==w.length||this.shared.constructor!==w.constructor)
   this.shared=new w.constructor(new SharedArrayBuffer(w.byteLength));
  this.shared.set(w);
  return this.shared;
 }
 async run(module,job,count,stride,limit,onDone){
  const nBlocks=Math.ceil(count/stride),workers=Math.min(limit,nBlocks),training=job.mode==='train';
  const rows=new Array(count),ctx={...job,w:this.snapshot(job.w)},kind=engineIndex(job.arch);
  const spec=job.sparse,key=spec?spec.bins+':'+spec.width:'dense';
  if(training&&(this.sum?.length!==job.w.length||this.layoutKey!==key)){
   this.sum=new Float64Array(job.w.length);
   this.sumMask=spec?new Uint8Array(spec.bins):null;
   this.layoutKey=key;this.free=[];
  }
  const sum=training?this.sum:null,sumMask=training?this.sumMask:null,waiting=new Map();let take=0,reduce=0,aborted=false;
  const loop=async lane=>{
   let first=true;
   while(!aborted&&take<nBlocks){
    const index=take++,start=index*stride,n=Math.min(stride,count-start);
    const buffer=training?(this.free.pop()??{
     gradient:new Float64Array(sum.length),dirty:spec?new Uint8Array(spec.bins):null
    }):null;
    const gradient=buffer?.gradient??null,dirty=buffer?.dirty??null;
    const msg={start,count:n,gradient,dirty};
    if(first){
     msg.ctx=ctx;
     if(!lane.modules.has(kind))msg.module=module;
    }
    const transfer=gradient?[gradient.buffer]:[];
    if(dirty)transfer.push(dirty.buffer);
    const result=await lane.run(msg,transfer);
    if(aborted)return;
    lane.modules.add(kind);first=false;
    for(let i=0;i<n;i++)rows[start+i]=result.rows[i];
    if(training){
     // Keep a deterministic reduction order while scheduling short blocks on whichever lane is free.
     waiting.set(index,result);
     while(waiting.has(reduce)){
      const {gradient,dirty}=waiting.get(reduce);
      addBlock(sum,gradient,reduce===0,sumMask,dirty,spec);waiting.delete(reduce++);
      if(this.free.length<workers)this.free.push({gradient,dirty});
     }
    }
    onDone?.(start,n);
   }
  };
  try{
   while(this.lanes.length<workers)this.lanes.push(new Lane(this.create));
   await Promise.all(this.lanes.slice(0,workers).map(loop));
   return {rows,gradient:sum,workers};
  }catch(e){
   aborted=true;this.trim(0);
   throw e;
  }
 }
}
