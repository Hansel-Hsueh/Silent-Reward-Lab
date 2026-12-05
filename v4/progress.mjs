// Checkpoints retain only bounded windows; evaluations never enter training traces.
export const DEFAULT_LATEST_EVERY=500, DEFAULT_VERIFY_EVERY=100;
export const FIXED_SEED=800000, DEFAULT_VERIFY_COUNT=8, MAX_VERIFY_COUNT=256, HISTORY_LIMIT=200;
export const TRACE_BLOCK=100, TRACE_HORIZON=5000, TRACE_MAX_POINTS=TRACE_HORIZON/TRACE_BLOCK;
const MAX_INTERVAL=1_000_000;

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
  const points=raw.points.map(b=>{
    if(!b||!Number.isSafeInteger(b.start)||b.start<=prevEnd||b.start<=seq-TRACE_HORIZON||
      b.end!==b.start+TRACE_BLOCK-1||b.end>seq||!Number.isFinite(b.reward)||Math.abs(b.reward)>1e15||
      !Number.isFinite(b.floor)||b.floor<0||b.floor>10000||
      !Number.isInteger(b.wins)||b.wins<0||b.wins>TRACE_BLOCK)err();
    prevEnd=b.end;
    return {start:b.start,end:b.end,reward:b.reward,floor:b.floor,wins:b.wins};
  });
  let pending=null;
  if(raw.pending!==null){
    const b=raw.pending;
    if(!b||!Number.isSafeInteger(b.start)||b.start<=prevEnd||!Number.isInteger(b.n)||
      b.n<1||b.n>=TRACE_BLOCK||b.start+b.n-1>seq||!Number.isFinite(b.reward)||Math.abs(b.reward)>1e15*TRACE_BLOCK||
      !Number.isFinite(b.floor)||b.floor<0||b.floor>10000*TRACE_BLOCK||
      !Number.isInteger(b.wins)||b.wins<0||b.wins>b.n)err();
    pending={start:b.start,n:b.n,reward:b.reward,floor:b.floor,wins:b.wins};
  }
  return {points,pending};
}
export function restoreProgress(raw,seq){
  if(raw===undefined)return emptyProgress(); // older v4 checkpoints have no trajectory
  const err=()=>{throw Error('v4 检查点中的近期轨迹无效')};
  if(!raw||!Number.isInteger(raw.verifyEvery))err();
  function series(list,evaluation){
    if(!Array.isArray(list)||list.length>HISTORY_LIMIT)err();let prev=evaluation?-1:0;
    return list.map(p=>{
      if(!p||!Number.isSafeInteger(p.seq)||p.seq<=prev||p.seq>seq||!Number.isFinite(p.floor)||
        p.floor<0||p.floor>10000||!Number.isFinite(p.reward)||Math.abs(p.reward)>1e15)err();
      prev=p.seq;const {floor,reward}=p;
      if(!evaluation){if(p.win!==0&&p.win!==1)err();return {seq:prev,floor,reward,win:p.win}}
      if(!validCount(p.n)||!Number.isInteger(p.wins)||p.wins<0||p.wins>p.n)err();
      return {seq:prev,n:p.n,floor,reward,wins:p.wins};
    });
  }
  const train=series(raw.train,false),validation=series(raw.validation,true);
  return {
    latestEvery:checkLatestEvery(raw.latestEvery),verifyEvery:checkVerifyEvery(raw.verifyEvery),
    verifyCount:checkVerifyCount(raw.verifyCount),train,validation,
    trainTrace:restoreTrainTrace(raw.trainTrace,seq,train)
  };
}
