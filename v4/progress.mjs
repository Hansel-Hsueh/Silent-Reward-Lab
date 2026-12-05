// Checkpoints retain only a bounded window; evaluations never enter the training series.
export const DEFAULT_LATEST_EVERY=500, DEFAULT_VERIFY_EVERY=100;
export const FIXED_SEED=800000, DEFAULT_VERIFY_COUNT=8, MAX_VERIFY_COUNT=256, HISTORY_LIMIT=200;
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
export const emptyProgress=()=>({
  latestEvery:DEFAULT_LATEST_EVERY,verifyEvery:DEFAULT_VERIFY_EVERY,verifyCount:DEFAULT_VERIFY_COUNT,
  train:[],validation:[]
});
function append(list,p){
  if(list.at(-1)?.seq===p.seq)list[list.length-1]=p;
  else{list.push(p);if(list.length>HISTORY_LIMIT)list.shift()}
}
export function logTraining(p,seq,r){append(p.train,{seq,floor:r.floor,reward:r.total,win:r.win})}
export function logValidation(p,seq,rows){
  const n=rows.length;
  if(n!==checkVerifyCount(p.verifyCount))throw Error('固定验证局数不符');
  const point={seq,n,floor:rows.reduce((s,x)=>s+x.floor,0)/n,
    reward:rows.reduce((s,x)=>s+x.total,0)/n,wins:rows.reduce((s,x)=>s+x.win,0)};
  append(p.validation,point);return point;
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
  return {
    latestEvery:checkLatestEvery(raw.latestEvery),verifyEvery:checkVerifyEvery(raw.verifyEvery),
    verifyCount:checkVerifyCount(raw.verifyCount),train:series(raw.train,false),validation:series(raw.validation,true)
  };
}
