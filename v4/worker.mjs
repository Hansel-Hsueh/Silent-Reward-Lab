import {engine} from '../engine.mjs';
import {dueAuto} from '../autosave.mjs';
import {batchSize,workerCount} from '../batching.mjs';
import {EpisodePool} from '../episode-pool.mjs';
import {checkpointHeader,commit,fresh,save,load} from './train.mjs';
import {boundarySize,play} from './batch.mjs';
import {layoutNew} from './shape.mjs';
import {applyRecipe,normalizeRecipe} from './rewards.mjs';
import {checkLatestEvery,checkVerifyEvery,checkVerifyCount,logValidation} from './progress.mjs';

const wasm=fetch('/sts-public.wasm').then(r=>{
  if(!r.ok)throw Error('加载公开引擎失败');return r.arrayBuffer();
}).then(WebAssembly.compile);
const ready=wasm.then(engine),pool=new EpisodePool();
let workers=typeof Worker==='undefined'?1:Math.min(4,navigator.hardwareConcurrency||2);
let state,latest=null,best=null,saveError='',startupWarning='',laneWarning='';
let defaults={};
async function preferences(patch){
  const response=await fetch('/api/v4/defaults',{
    method:patch?'POST':'GET',headers:{'Content-Type':'application/json','X-Reward-Lab':'v4-defaults'},
    body:patch?JSON.stringify(patch):undefined,signal:AbortSignal.timeout(10000)
  });
  const data=await response.json();
  if(!response.ok)throw Error(data.error??'默认配置写盘失败');
  defaults=data;
}
function newState(network){
  const next=fresh({...network,cfg:defaults.reward?.cfg,minibatch:defaults.performance?.minibatch??2*workers});
  next.progress.latestEvery=checkLatestEvery(defaults.latest?.every);
  next.progress.verifyEvery=checkVerifyEvery(defaults.validation?.every);
  next.progress.verifyCount=checkVerifyCount(defaults.validation?.count);
  return next;
}
async function initialize(){
  try{
    await preferences();
    if(defaults.network)layoutNew(defaults.network.shape);
    if(defaults.performance)workers=typeof Worker==='undefined'?1:workerCount(defaults.performance.workers);
    state=newState(defaults.network);
  }catch(e){
    defaults={};state=newState();startupWarning='未能读取默认配置，暂用内置配置：'+e.message;
  }
}
const pending=new Set();
const experimentQuery=new URL(import.meta.url).search;

async function disk(kind,body){
  const r=await fetch('/api/v4/'+kind+experimentQuery,{
    method:body?'POST':'GET',
    headers:{'X-Reward-Lab':'v4-checkpoint',...(body?{'Content-Type':'application/json'}:{})},
    body,signal:AbortSignal.timeout(30000)
  });
  const data=await r.json().catch(()=>null);
  if(!r.ok||!data)throw Error(data?.error??`本地服务返回 HTTP ${r.status}`);
  if(body===undefined){
    const file=r.headers.get('X-Checkpoint-File');
    if(!file)throw Error('本地服务未返回存档位置，请重启本地服务');
    return {checkpoint:data,file};
  }
  return data;
}

async function flushSaves(){
  if(!pending.size)return;
  let body;const errors=[];
  for(const kind of pending){
    try{
      if(kind==='best'){
        const header={...checkpointHeader(state),validation:state.progress.validation.at(-1)};
        const prior=await disk('best/check',JSON.stringify(header));
        if(prior.seq!==state.seq||typeof prior.eligible!=='boolean')throw Error('best 判优无效');
        if(!prior.eligible){best=prior;pending.delete(kind);continue}
      }
      body??=JSON.stringify(save(state));
      const receipt=await disk(kind==='latest-manual'?'latest/manual':kind,body);
      if(receipt.seq!==state.seq||typeof receipt.file!=='string')throw Error('未收到有效的写盘确认');
      if(kind!=='best')latest=receipt;
      else best=receipt;
      pending.delete(kind);
    }catch(e){errors.push(`${kind}：${e.message}`)}
  }
  saveError=errors.join('；');
}

async function episodes(call,module,mode,count){
  const result=await play(call,module,pool,state,mode,count,laneWarning?1:workers,false,true);
  if(result.fallback){
    laneWarning=result.fallback+'；本批已在单路完成，训练可继续。重新应用并行设置可重试。';
  }
  return result;
}
async function validate(call,module){
  const {rows}=await episodes(call,module,'eval',state.progress.verifyCount);
  logValidation(state.progress,state.seq,rows);pending.add('best');
  return rows[0].log;
}

function replace(model){state=model;pending.clear();best=null;saveError=''}
async function handle({op,settings,ck:input,every,count,batched=false,performance,cfg,display}){
  const call=await ready,module=await wasm;
  if(!state)await initialize();
  let ck,replay,bill,rewardChanged=false,msg='',warning='';
  const affectsSave=['train','eval','latest-settings','refresh-latest','verify-settings','performance','reward-settings'];
  if(pending.size&&affectsSave.includes(op)){
    throw Error('请先重试未完成的保存，或导出当前检查点');
  }
  switch(op){
    case 'info':warning=startupWarning;break;
    case 'fresh':{
      const shape=layoutNew(settings?.shape).shape;
      const network={shape,ascension:settings.ascension,cap:settings.cap};
      const next=newState(network);
      await preferences({network});replace(next);break;
    }
    case 'reward-settings':{
      const recipe=normalizeRecipe(cfg);
      await preferences({reward:{cfg:recipe,display}});
      rewardChanged=applyRecipe(state,recipe);
      if(rewardChanged){best=null;msg='新奖励配方已应用；旧权重与优化器已保留。'}
      break;
    }
    case 'performance':{
      const next=workerCount(performance?.workers),size=batchSize(performance?.minibatch);
      const available=typeof Worker==='undefined'?1:next;
      await preferences({performance:{workers:available,minibatch:size}});
      workers=available;state.settings.minibatch=size;pool.trim(workers);laneWarning='';break;
    }
    case 'load':replace(load(input));break;
    case 'load-latest':{
      const {checkpoint,file}=await disk('latest');
      replace(load(checkpoint));
      latest={seq:state.seq,file};
      break;
    }
    case 'latest-settings':{
      const interval=checkLatestEvery(every);await preferences({latest:{every:interval}});
      state.progress.latestEvery=interval;break;
    }
    case 'refresh-latest':pending.add('latest-manual');break;
    case 'verify-settings':{
      const verifyEvery=checkVerifyEvery(every),verifyCount=checkVerifyCount(count);
      await preferences({validation:{every:verifyEvery,count:verifyCount}});
      if(verifyCount!==state.progress.verifyCount)best=null;
      Object.assign(state.progress,{verifyEvery,verifyCount});break;
    }
    case 'save':ck=save(state);break;
    case 'train':{
      const n=batched?boundarySize(state):1;
      const batch=await episodes(call,module,'train',n);
      commit(state,batch.rows,batch.gradient);
      const last=batch.rows.at(-1);
      bill={seq:state.seq,counts:last.counts,total:last.total};
      msg=`本批 ${n} 局 / ${batch.workers} 路；末局种子 ${last.seed}，楼层 ${last.floor}，`+
        `${last.stop}，奖励 ${last.total.toFixed(2)}`;
      if(dueAuto(state.seq,state.progress.latestEvery))pending.add('latest');
      if(dueAuto(state.seq,state.progress.verifyEvery)){
        try{replay=await validate(call,module)}catch(e){warning='自动验证失败：'+e.message}
      }
      break;
    }
    case 'eval':replay=await validate(call,module);break;
    case 'retry':break;
    default:throw Error('未知的 v4 操作');
  }
  // Validation and its history have been committed before building a boundary snapshot.
  if(['train','eval','refresh-latest','retry'].includes(op))await flushSaves();
  postMessage({op,seq:state.seq,d:state.model.L.d,shape:state.model.L.shape??null,n:state.model.L.size,s:state.settings,
    progress:state.progress,workers,updates:state.opt.t,msg,ck,replay,bill,rewardChanged,latest,best,saveError,warning,
    rewardDefault:defaults.reward,laneWarning});
}

// Serialize disk operations with model updates, including requests from other UI events.
let queue=Promise.resolve();
onmessage=({data})=>{queue=queue.then(()=>handle(data)).catch(e=>postMessage({op:data.op,error:e.message}))};
