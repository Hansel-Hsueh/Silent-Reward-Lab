// Checkpoints retain only bounded windows; evaluations never enter training traces.
import {progress as spec,checkedProgressRow} from './checkpoint-schema.mjs';

export const {latestEvery:DEFAULT_LATEST_EVERY,verifyEvery:DEFAULT_VERIFY_EVERY,verifyCount:DEFAULT_VERIFY_COUNT,
  fixedSeed:FIXED_SEED,seedStride:SEED_STRIDE,maxVerifyCount:MAX_VERIFY_COUNT,historyLimit:HISTORY_LIMIT,
  traceBlock:TRACE_BLOCK,traceHorizon:TRACE_HORIZON,maxInterval:MAX_INTERVAL}=spec;
export const TRACE_MAX_POINTS=Math.floor(TRACE_HORIZON/TRACE_BLOCK);

function interval(n,label){
  if(!Number.isInteger(n)||n<0||n>MAX_INTERVAL)throw Error(`${label}须为 0–${MAX_INTERVAL} 的整数`);
  return n;
}
export const checkLatestEvery=(n=DEFAULT_LATEST_EVERY)=>interval(n,'latest 刷新间隔');
export const checkVerifyEvery=(n=DEFAULT_VERIFY_EVERY)=>interval(n,'自动验证间隔');
const validCount=n=>Number.isInteger(n)&&n>=1&&n<=MAX_VERIFY_COUNT;
export function checkVerifyCount(n=DEFAULT_VERIFY_COUNT){
  if(!validCount(n))throw Error(`验证种子数须为 1–${MAX_VERIFY_COUNT} 的整数`);
  return n;
}
export const emptyTrainTrace=()=>({points:[],pending:null});
export const emptyProgress=()=>({
  latestEvery:DEFAULT_LATEST_EVERY,verifyEvery:DEFAULT_VERIFY_EVERY,verifyCount:DEFAULT_VERIFY_COUNT,
  train:[],validation:[],trainTrace:emptyTrainTrace()
});
export function resetHistory(p){
  p.train=[];p.validation=[];p.trainTrace=emptyTrainTrace();
}
function append(list,p){
  if(list.at(-1)?.seq===p.seq)list[list.length-1]=p;
  else{list.push(p);if(list.length>HISTORY_LIMIT)list.shift()}
}
export function appendTrainTrace(trace,seq,r){
  let b=trace.pending;
  if(!b||seq!==b.start+b.n)b=trace.pending={start:seq,n:0,reward:0,floor:0,wins:0};
  b.n++;b.reward+=r.total;b.floor+=r.floor;b.wins+=r.win;
  if(b.n===TRACE_BLOCK){
    trace.points.push({
      start:b.start,end:seq,reward:b.reward/TRACE_BLOCK,floor:b.floor/TRACE_BLOCK,wins:b.wins
    });
    trace.pending=null;
  }
  while(trace.points.length&&trace.points[0].start<=seq-TRACE_HORIZON)trace.points.shift();
}
export function logTraining(p,seq,r){
  append(p.train,{seq,floor:r.floor,reward:r.total,win:r.win});
  if(!p.trainTrace)p.trainTrace=emptyTrainTrace();
  appendTrainTrace(p.trainTrace,seq,r);
}
export function logValidation(p,seq,rows){
  const n=rows.length;
  if(n!==checkVerifyCount(p.verifyCount))throw Error('固定验证局数不符');
  const point={seq,n,floor:rows.reduce((s,x)=>s+x.floor,0)/n,
    reward:rows.reduce((s,x)=>s+x.total,0)/n,wins:rows.reduce((s,x)=>s+x.win,0)};
  append(p.validation,point);return point;
}
function restoreTrainTrace(raw,seq,trainRows){
  if(raw===undefined){
    const trace=emptyTrainTrace();
    for(const row of trainRows)appendTrainTrace(trace,row.seq,{total:row.reward,floor:row.floor,win:row.win});
    return trace;
  }
  const err=()=>{throw Error('v4 检查点中的百局训练轨迹无效')};
  if(!raw||!Array.isArray(raw.points)||raw.points.length>TRACE_MAX_POINTS)err();
  let prevEnd=0;
  const points=raw.points.map(row=>{
    const b=checkedProgressRow('tracePoint',row,seq);
    if(!b||b.start<=prevEnd||b.start<=seq-TRACE_HORIZON||b.end!==b.start+TRACE_BLOCK-1)err();
    prevEnd=b.end;
    return b;
  });
  let pending=null;
  if(raw.pending!==null){
    pending=checkedProgressRow('tracePending',raw.pending,seq);
    if(!pending||pending.start<=prevEnd||pending.start+pending.n-1>seq)err();
  }
  return {points,pending};
}
export function restoreProgress(raw,seq){
  if(raw===undefined)return emptyProgress(); // older v4 checkpoints have no trajectory
  const err=()=>{throw Error('v4 检查点中的近期轨迹无效')};
  if(!raw||!Number.isInteger(raw.verifyEvery))err();
  function series(key){
    const list=raw[key];
    if(!Array.isArray(list)||list.length>HISTORY_LIMIT)err();let prev=-1;
    return list.map(row=>{
      const p=checkedProgressRow(key,row,seq);
      if(!p||p.seq<=prev)err();
      prev=p.seq;
      return p;
    });
  }
  const train=series('train'),validation=series('validation');
  return {
    latestEvery:checkLatestEvery(raw.latestEvery),verifyEvery:checkVerifyEvery(raw.verifyEvery),
    verifyCount:checkVerifyCount(raw.verifyCount),train,validation,
    trainTrace:restoreTrainTrace(raw.trainTrace,seq,train)
  };
}
