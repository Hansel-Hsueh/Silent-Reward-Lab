import {create,forwardLegacyFrame,MODEL,BINS} from './model.mjs';
import {legacy as legacySpec,samples as sampleSpec,version} from './checkpoint-schema.mjs';
import {create2,forwardLatentFrame} from './latent.mjs';
import {Frame,FrozenCache} from './kernel.mjs';
import {FramePool} from './frame-pool.mjs';
import {BASE_FRAME_BYTES,MAX_FRAME_BYTES} from './frame-budget.mjs';
import {withGradientArena} from './linear-simd.mjs';
import {ObservationBudget} from './observation-budget.mjs';
import {replayDecision} from './replay-log.mjs';
import {FeatureCodec} from './features.mjs';
import {MODEL2,standard} from './shape.mjs';
import {encode,context,rememberBoard} from './encoder.mjs';
import {publicEvent} from './public-event.mjs';
import {episode,rng,checkCap,checkGamma,checkLR,checkAscension} from '../policy.mjs';
import {applyAdam,discounted} from './optimizer.mjs';
import {readBlob,toBlob} from '../tensor-codec.mjs';
import {emptyProgress,FIXED_SEED,logTraining,restoreProgress} from './progress.mjs';

import {defaultRecipe,normalizeRecipe,rewardRules} from './rewards.mjs';

const ONLY_ACTION=Float64Array.of(1);
const OBS_BYTES=4*1024*1024;
const engines=new WeakMap();
export function trimLocalFrames(call,limit){engines.get(call)?.frames?.trim(limit,Infinity)}
export function integer(n,lo,hi){
  if(!Number.isSafeInteger(n)||n<lo||n>hi)throw Error(`v4 整数须为 ${lo}–${hi}`);
  return n;
}
export const checkSamples=n=>integer(n,sampleSpec.min,sampleSpec.max);
export function fresh(settings={}){
  const {shape,d,ascension=20,cap=2200,gamma=.997,lr=.001,samples=sampleSpec.fresh,cfg=defaultRecipe,minibatch=1}=settings;
  const model=shape!==undefined||d===undefined?create2(shape??standard):create(d),n=model.w.length;
  return {model,opt:{m:new Float32Array(n),v:new Float32Array(n),t:0},seq:0,progress:emptyProgress(),
    settings:{ascension:checkAscension(ascension),cap:checkCap(cap),gamma:checkGamma(gamma),lr:checkLR(lr),
      samples:checkSamples(samples),cfg:normalizeRecipe(cfg),minibatch:integer(minibatch,1,64)}};
}

// No weight mutation in a rollout. The same kernel serves local and pooled episodes.
export function rollout(call,model,settings,seed,options={}){
  const {train=false,record=false,gradient=null,dirty=null,cache=true,retain=true,measure=false,simd=true}=options;
  const limit=train&&settings.samples===0?MAX_FRAME_BYTES:BASE_FRAME_BYTES;
  const budget=Math.max(0,Math.min(limit,options.frameBytes??BASE_FRAME_BYTES));
  const obsBudget=Math.max(0,Math.min(OBS_BYTES,options.obsBytes??OBS_BYTES));
  const {L,w}=model,bins=L.shape?.bins??BINS,forward=L.shape?forwardLatentFrame:forwardLegacyFrame;
  let engine=engines.get(call),engineMs=0;
  const started=measure?performance.now():0;
  const stepCall=measure?cmd=>{
    const t=performance.now(),next=call(cmd);engineMs+=performance.now()-t;return next;
  }:call;
  if(!engine){engine={catalog:stepCall({cmd:'info'}),codec:null};engines.set(call,engine)}
  if(engine.codec?.bins!==bins)engine.codec=new FeatureCodec(engine.catalog,bins);
  const ctx=context(engine.catalog,settings.ascension,bins,engine.codec);
  const frozen=cache?new FrozenCache():null;
  const kept=[],rewards=[],sampleRand=rng(seed^0x39a70),decisions={combat:0,management:0};
  const scratch=engine.scratch??=new Frame(),pool=engine.frames??=new FramePool();
  const full=train&&settings.samples===0,slots=full?settings.cap:settings.samples;
  const choices=full?new Uint32Array(settings.cap):null;
  const observations=full&&obsBudget>0?new ObservationBudget(obsBudget):null;
  if(train)pool.trim(retain?budget:0,slots);
  let arena=null;
  function project(obs,frame,keep){
    frame.simd=simd;frame.forwardArena=arena;
    return forward(model,obs,frame,keep,frozen,true);
  }
  function backprop(frame,i,ret){
    const delta=ret-frame.value;
    frame.grad=scratch.grad;
    frame.reverse(gradient,i,Math.max(-12,Math.min(12,delta)),.5*Math.max(-2,Math.min(2,delta)),dirty,arena);
    scratch.grad=frame.grad;
  }
  // Keep a chronological prefix of tapes / encoded inputs for full coverage.
  // Once both budgets run out, only the remaining steps need a fresh encoding.
  let reforwardMs=0,retainedBytes=0,allowMore=retain&&budget>0,replayNeeded=false,frameSteps=0;
  function remember(view,ctx){
    if(view.public_obs_rev!==1)throw Error('v4 requires public engine');
    const screen=view.obs.screen;
    if(screen.type==='event'&&screen.id==='Match and Keep!'){
      rememberBoard(ctx,view.obs,publicEvent(screen));
    }
  }
  const agent={
    pick(view,rand,greedy,step){
      const branch=view.obs.screen.combat?'combat':'management';decisions[branch]++;
      // Advance the reservoir RNG at the same steps as the former implementation.
      const slot=!train?-1:full?step:step<slots?step:Math.floor(sampleRand()*(step+1));
      const keep=full?!replayNeeded:slot>=0&&slot<slots;
      const previous=keep?kept[slot]?.frame:null;
      const retained=keep&&(previous||allowMore)?previous??pool.take():null;
      const oldBytes=previous?.bytes()??0;
      const needForward=!!retained||record||view.legal.length!==1;
      const obs=(needForward||keep&&(!full||observations))?encode(view,ctx):null;
      let p=ONLY_ACTION,value;
      if(needForward){
        const frame=project(obs,retained??scratch,!!retained);
        p=frame.probs;value=frame.value;
      }else if(!obs)remember(view,ctx);
      let i=0;
      if(greedy){for(let j=1;j<p.length;j++)if(p[j]>p[i])i=j}
      else{let u=rand();while(i+1<p.length&&(u-=p[i])>0)i++}
      if(full)choices[step]=i;
      if(keep){
        retainedBytes-=oldBytes;
        const bytes=retained?.bytes()??0;
        if(retained&&retainedBytes+bytes<=budget){
          retainedBytes+=bytes;pool.trim(budget-retainedBytes,slots);
          kept[slot]={step,i,frame:retained};
          if(full)frameSteps++;
        }else{
          if(retained){pool.put(retained,budget-retainedBytes,slots);allowMore=false}
          if(!full||observations?.keep(obs))kept[slot]={step,i,obs};
          else replayNeeded=true;
        }
      }
      return {i,p,extra:record?{value,branch}:undefined};
    },
    transition(_view,_action,_next,reward){if(train)rewards.push(reward)},
    finish(){
      if(!train)return;
      const returns=discounted(rewards,settings.gamma);
      for(const sample of kept){
        let frame=sample.frame;
        if(!frame){
          const t=measure?performance.now():0;
          frame=project(sample.obs,scratch,true);
          if(measure)reforwardMs+=performance.now()-t;
        }
        backprop(frame,sample.i,returns[sample.step]);
      }
      if(!replayNeeded)return;
      const replayCtx=context(engine.catalog,settings.ascension,bins,engine.codec);
      const replayAgent={
        pick(view,_rand,_greedy,step){
          const i=choices[step];
          if(step>=returns.length||i>=view.legal.length)throw Error('全步反传：动作回放不一致');
          if(step<kept.length)remember(view,replayCtx);
          else backprop(project(encode(view,replayCtx),scratch,true),i,returns[step]);
          return {i};
        },
        transition(){}
      };
      const replay=episode(stepCall,w,seed,settings.cfg,{...settings,agent:replayAgent,rewardRules});
      if(replay.steps!==returns.length)throw Error('全步反传：回放步数不一致');
    }
  };
  try{
    const result=withGradientArena(train&&simd,w,gradient,ctx=>{
      arena=ctx;
      return episode(stepCall,w,seed,settings.cfg,{...settings,train,record,agent,rewardRules,describeDecision:replayDecision});
    });
    return {...result,decisions,samples:full?result.steps:kept.length,
      ...(measure?{engineMs,rolloutMs:performance.now()-started,
        ...(full?{reforwardMs,retainedBytes,frameSteps,obsSteps:kept.length-frameSteps,replaySteps:result.steps-kept.length}:{})}:{})};
  }finally{
    scratch.forwardArena=null;
    for(const sample of kept)if(sample.frame)pool.put(sample.frame,budget,slots);
  }
}
export function commit(state,rows,gradient){
  applyAdam(state.model.w,state.opt,gradient,rows.reduce((n,row)=>n+row.samples,0),state.settings.lr);
  for(const row of rows)logTraining(state.progress,++state.seq,row);
}
export function run(call,state,options={}){
  const {train=true,seed=train?state.seq*2+1:FIXED_SEED}=options;
  const gradient=train?new Float64Array(state.model.w.length):null;
  const result=rollout(call,state.model,state.settings,seed,{...options,train,gradient});
  if(train)commit(state,[result],gradient);
  return result;
}

export function checkpointHeader(state){
  const {L}=state.model;
  return {v:version,model:L.shape?MODEL2:MODEL,...(L.shape?{shape:{...L.shape}}:{}),
    d:L.d,seq:state.seq,updates:state.opt.t,settings:{...state.settings}};
}
export function save(state){
  const {opt,model,progress}=state;
  return {...checkpointHeader(state),progress:structuredClone(progress),weights:toBlob(model.w),
    adam:{m:toBlob(opt.m),v:toBlob(opt.v),t:opt.t}};
}
export function load(checkpoint){
  if(checkpoint?.v!==version||![MODEL,MODEL2].includes(checkpoint.model)||!checkpoint.settings||!checkpoint.adam){
    throw Error('不是兼容的 v4 检查点');
  }
  const {model,d,shape,settings,seq,updates,adam,weights,progress}=checkpoint,legacy=model===MODEL;
  if(legacy?!legacySpec.widths.includes(d)||shape!=null:!shape||shape.d!==d)throw Error('v4 检查点结构不完整');
  const state=fresh({samples:sampleSpec.legacy,...settings,d,shape:legacy?undefined:shape});
  state.seq=integer(seq,0,1e9);
  state.opt.t=integer(adam.t,+(seq>0),seq);
  if(state.opt.t!==(updates===undefined?seq:updates))throw Error('v4 更新计数不一致');
  state.progress=restoreProgress(progress,state.seq);
  readBlob(weights,state.model.w);readBlob(adam.m,state.opt.m);readBlob(adam.v,state.opt.v,true);
  return state;
}
