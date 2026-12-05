import {checkAscension,checkCap,checkGamma,checkLR} from '../policy.mjs';
import {engine} from '../engine.mjs';
import {dueAuto} from '../autosave.mjs';
import {batchSize,defaultWorkers,workerCount} from '../batching.mjs';
import {EpisodePool} from '../episode-pool.mjs';
import {model} from '../model-binding.mjs';

const wasm=fetch('/sts-public.wasm').then(r=>{
  if(!r.ok)throw Error('加载公开引擎失败');return r.arrayBuffer();
}).then(WebAssembly.compile);
const ready=wasm.then(engine),pool=new EpisodePool();
const {apiBase,defaultsHeader,checkpointHeaderName,rewards,progress:prog}=model;
const builtinWorkers=defaultWorkers(navigator.hardwareConcurrency,typeof Worker!=='undefined');
let workers=builtinWorkers;
let state,latest=null,best=null,saveError='',startupWarning='',laneWarning='',playback=null,replayId=0;
let defaults={};

async function preferences(patch){
  const response=await fetch(`${apiBase}/defaults`,{
    method:patch?'POST':'GET',
    headers:{'Content-Type':'application/json','X-Reward-Lab':defaultsHeader},
    body:patch?JSON.stringify(patch):undefined,
    signal:AbortSignal.timeout(10000)
  });
  const data=await response.json();
  if(!response.ok)throw Error(data.error??'默认配置写盘失败');
  defaults=data;
}
function newState(network){
  const next=model.fresh({
    ...network,...defaults.training,cfg:defaults.reward?.cfg,
    minibatch:defaults.performance?.minibatch??2*workers
  });
  next.progress.latestEvery=prog.checkLatestEvery(defaults.latest?.every);
  next.progress.verifyEvery=prog.checkVerifyEvery(defaults.validation?.every);
  next.progress.verifyCount=prog.checkVerifyCount(defaults.validation?.count);
  return next;
}
async function initialize(){
  try{
    await preferences();
    if(defaults.network)model.validateShape(defaults.network.shape);
    if(defaults.performance)workers=typeof Worker==='undefined'?1:workerCount(defaults.performance.workers);
    state=newState(defaults.network);
  }catch(e){
    defaults={};workers=builtinWorkers;state=newState();startupWarning='未能读取默认配置，暂用内置配置：'+e.message;
  }
}

const pending=new Set();
const experimentQuery=new URL(import.meta.url).search;

async function disk(kind,body){
  const r=await fetch(`${apiBase}/${kind}${experimentQuery}`,{
    method:body?'POST':'GET',
    headers:{'X-Reward-Lab':checkpointHeaderName,...(body?{'Content-Type':'application/json'}:{})},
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
        const header={...model.checkpointHeader(state),validation:state.progress.validation.at(-1)};
        const prior=await disk('best/check',JSON.stringify(header));
        if(prior.seq!==state.seq||typeof prior.eligible!=='boolean')throw Error('best 判优无效');
        if(!prior.eligible){best=prior;pending.delete(kind);continue}
      }
      body??=JSON.stringify(model.save(state));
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
  const result=await model.play(call,module,pool,state,mode,count,laneWarning?1:workers,false,{recover:true});
  if(result.fallback){
    laneWarning=result.fallback+'；本批已在单路完成，重新应用并行设置可重试。';
  }
  return result;
}
async function validate(call,module){
  const {rows}=await episodes(call,module,'eval',state.progress.verifyCount);
  prog.logValidation(state.progress,state.seq,rows);pending.add('best');
  playback=new model.ValidationReplay(state,rows,++replayId);
  return {replaySet:playback.summary,replay:playback.at(call,0)};
}

function replace(next){state=next;pending.clear();best=null;saveError='';playback=null}

async function handle({op,settings,ck:input,every,count,batched=false,performance:perf,cfg,display,index,id}){
  const call=await ready,module=await wasm;
  if(!state)await initialize();
  let ck,replay,replaySet,bill,timing=null,rewardChanged=false,trainingChanged=false,msg='',warning='';
  const affectsSave=[
    'train','eval','latest-settings','refresh-latest','verify-settings',
    'performance','reward-settings','training-settings'
  ];
  if(pending.size&&affectsSave.includes(op)){
    throw Error('请先重试未完成的保存，或导出当前检查点');
  }
  switch(op){
    case 'info':warning=startupWarning;break;
    case 'fresh':{
      const shape=model.validateShape(settings?.shape).shape;
      const network={shape};
      const next=newState(network);
      await preferences({network});replace(next);break;
    }
    case 'training-settings':{
      const training={
        ascension:checkAscension(settings.ascension),
        cap:checkCap(settings.cap),
        lr:checkLR(settings.lr),
        gamma:checkGamma(settings.gamma),
        samples:model.checkSamples(settings.samples)
      };
      await preferences({training});
      const scopeChanged=training.ascension!==state.settings.ascension||
        training.cap!==state.settings.cap||training.gamma!==state.settings.gamma;
      Object.assign(state.settings,training);
      if(scopeChanged){
        trainingChanged=true;
        prog.resetHistory(state.progress);best=null;playback=null;
      }
      msg='训练配置已应用。';break;
    }
    case 'reward-settings':{
      const recipe=rewards.normalizeRecipe(cfg);
      await preferences({reward:{cfg:recipe,display}});
      rewardChanged=rewards.applyRecipe(state,recipe);
      if(rewardChanged){best=null;playback=null;msg='新奖励配方已应用。'}
      break;
    }
    case 'performance':{
      const next=workerCount(perf?.workers),size=batchSize(perf?.minibatch);
      const available=typeof Worker==='undefined'?1:next;
      await preferences({performance:{workers:available,minibatch:size}});
      workers=available;state.settings.minibatch=size;pool.trim(workers);laneWarning='';break;
    }
    case 'load':replace(model.load(input));break;
    case 'load-latest':{
      const {checkpoint,file}=await disk('latest');
      replace(model.load(checkpoint));
      latest={seq:state.seq,file};
      break;
    }
    case 'latest-settings':{
      const interval=prog.checkLatestEvery(every);
      await preferences({latest:{every:interval}});
      state.progress.latestEvery=interval;break;
    }
    case 'refresh-latest':pending.add('latest-manual');break;
    case 'verify-settings':{
      const verifyEvery=prog.checkVerifyEvery(every),verifyCount=prog.checkVerifyCount(count);
      await preferences({validation:{every:verifyEvery,count:verifyCount}});
      if(verifyCount!==state.progress.verifyCount)best=null;
      Object.assign(state.progress,{verifyEvery,verifyCount});break;
    }
    case 'save':ck=model.save(state);break;
    case 'train':{
      const n=batched?model.boundarySize(state):1,t0=performance.now();
      const batch=await episodes(call,module,'train',n);
      model.commit(state,batch.rows,batch.gradient);
      const ms=performance.now()-t0,steps=batch.rows.reduce((sum,row)=>sum+row.steps,0);
      timing={episodes:n,steps,ms,workers:batch.workers};
      const last=batch.rows.at(-1);
      bill={seq:state.seq,counts:last.counts,total:last.total};
      msg=`本批 ${n} 局 / ${batch.workers} 路；末局种子 ${last.seed}，楼层 ${last.floor}，`+
        `${last.stop}，奖励 ${last.total.toFixed(2)}`;
      if(dueAuto(state.seq,state.progress.latestEvery))pending.add('latest');
      if(dueAuto(state.seq,state.progress.verifyEvery)){
        try{({replaySet,replay}=await validate(call,module))}catch(e){warning='自动验证失败：'+e.message}
      }
      break;
    }
    case 'eval':({replaySet,replay}=await validate(call,module));break;
    case 'replay':{
      if(!playback)throw Error('请先运行固定验证');
      postMessage({op,replay:playback.at(call,index,id)});return;
    }
    case 'retry':break;
    default:throw Error('未知操作');
  }
  // Validation and its history have been committed before building a boundary snapshot.
  if(['train','eval','refresh-latest','retry'].includes(op))await flushSaves();
  postMessage({
    op,seq:state.seq,d:state.model.L.d,shape:state.model.L.shape??null,n:state.model.L.size,
    s:state.settings,progress:state.progress,workers,updates:state.opt.t,msg,ck,replaySet,replay,bill,timing,
    rewardChanged,latest,best,saveError,warning,rewardDefault:defaults.reward,trainingChanged,laneWarning
  });
}

// Serialize disk operations with model updates, including requests from other UI events.
let queue=Promise.resolve();
onmessage=({data})=>{queue=queue.then(()=>handle(data)).catch(e=>postMessage({op:data.op,error:e.message}))};
