import {create,forwardLegacyFrame,MODEL} from './model.mjs';
import {create2,forwardLatentFrame} from './latent.mjs';
import {Frame,FrozenCache} from './kernel.mjs';
import {FramePool} from './frame-pool.mjs';
import {FeatureCodec} from './features.mjs';
import {MODEL2,standard} from './shape.mjs';
import {encode,context,rememberBoard} from './encoder.mjs';
import {publicEvent} from './public-event.mjs';
import {episode,rng,checkCap,checkGamma,checkLR,checkAscension} from '../policy.mjs';
import {applyAdam,discounted} from './optimizer.mjs';
import {readBlob,toBlob} from '../tensor-codec.mjs';
import {emptyProgress,logTraining,restoreProgress} from './progress.mjs';

import {defaultRecipe,normalizeRecipe,rewardRules} from './rewards.mjs';

const ONLY_ACTION=Float64Array.of(1);
const FRAME_BYTES=24*1024*1024;
const engines=new WeakMap();
export function integer(n,lo,hi){
  if(!Number.isSafeInteger(n)||n<lo||n>hi)throw Error(`v4 整数须为 ${lo}–${hi}`);
  return n;
}
export const checkSamples=n=>integer(n,0,128);
export function fresh(settings={}){
  const {shape,d,ascension=20,cap=2200,gamma=.997,lr=.001,samples=0,cfg=defaultRecipe,minibatch=1}=settings;
  const model=shape!==undefined||d===undefined?create2(shape??standard):create(d),n=model.w.length;
  return {model,opt:{m:new Float32Array(n),v:new Float32Array(n),t:0},seq:0,progress:emptyProgress(),
    settings:{ascension:checkAscension(ascension),cap:checkCap(cap),gamma:checkGamma(gamma),lr:checkLR(lr),
      samples:checkSamples(samples),cfg:normalizeRecipe(cfg),minibatch:integer(minibatch,1,64)}};
}

// No weight mutation in a rollout. The same kernel serves local and pooled episodes.
export function rollout(call,model,settings,seed,options={}){
  const {train=false,record=false,gradient=null,dirty=null,cache=true,retain=true,measure=false}=options;
  const budget=Math.min(FRAME_BYTES,options.frameBytes??FRAME_BYTES);
  const {L,w}=model,bins=L.shape?.bins??2048,forward=L.shape?forwardLatentFrame:forwardLegacyFrame;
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
  if(train)pool.trim(budget,settings.samples);
  // Full coverage: keep only chosen indices + scalar rewards for the trajectory.
  // Recreate public observations with the same seed, frozen weights and menu filtering.
  const full=train&&settings.samples===0,choices=full?[]:null;
  function backprop(frame,i,ret){
    const delta=ret-frame.value;
    frame.reverse(gradient,i,Math.max(-12,Math.min(12,delta)),.5*Math.max(-2,Math.min(2,delta)),dirty);
  }
  let retainedBytes=0,allowMore=retain&&budget>0;
  const agent={
    pick(view,rand,greedy,step){
      const branch=view.obs.screen.combat?'combat':'management';decisions[branch]++;
      // Advance the reservoir RNG at the same steps as the former implementation.
      const slot=!train||full?-1:step<settings.samples?step:Math.floor(sampleRand()*(step+1));
      const keep=slot>=0&&slot<settings.samples;
      if(view.legal.length===1&&!keep&&!record){
        if(view.public_obs_rev!==1)throw Error('v4 requires public engine');
        const screen=view.obs.screen;
        if(screen.type==='event'&&screen.id==='Match and Keep!'){
          rememberBoard(ctx,view.obs,publicEvent(screen));
        }
        if(!greedy)rand();
        if(full)choices.push(0);
        return {i:0,p:ONLY_ACTION};
      }
      const obs=encode(view,ctx);frozen?.enter(view.obs.act);
      const previous=keep?kept[slot]?.frame:null;
      const retained=keep&&(previous||allowMore)?previous??pool.take():null;
      const oldBytes=previous?.bytes()??0;
      const frame=forward(model,obs,retained??scratch,!!retained,frozen),p=frame.probs;
      let i=0;
      if(greedy){for(let j=1;j<p.length;j++)if(p[j]>p[i])i=j}
      else{let u=rand();while(i+1<p.length&&(u-=p[i])>0)i++}
      if(full)choices.push(i);
      if(keep){
        retainedBytes-=oldBytes;
        if(retained&&retainedBytes+retained.bytes()<=budget){
          retainedBytes+=retained.bytes();pool.trim(budget-retainedBytes,settings.samples);
          kept[slot]={step,i,frame:retained};
        }else{
          if(retained){pool.put(retained,budget-retainedBytes,settings.samples);allowMore=false}
          kept[slot]={step,i,obs};
        }
      }
      return {i,p,extra:record?{value:frame.value,branch}:undefined};
    },
    transition(_view,_action,_next,reward){if(train)rewards.push(reward)},
    finish(){
      if(!train)return;
      const returns=discounted(rewards,settings.gamma);
      if(full){
        const replayCtx=context(engine.catalog,settings.ascension,bins,engine.codec);
        const replayAgent={
          pick(view,_rand,_greedy,step){
            const i=choices[step];
            if(i===undefined||i>=view.legal.length)throw Error('全步反传：动作回放不一致');
            frozen?.enter(view.obs.act);
            const obs=encode(view,replayCtx);
            backprop(forward(model,obs,scratch,true,frozen),i,returns[step]);
            return {i};
          },
          transition(){}
        };
        const replay=episode(stepCall,w,seed,settings.cfg,{...settings,agent:replayAgent,rewardRules});
        if(replay.steps!==choices.length)throw Error('全步反传：回放步数不一致');
        return;
      }
      let adjoints=scratch.grad;
      for(const sample of kept){
        const frame=sample.frame??forward(model,sample.obs,scratch,true,frozen);
        frame.grad=adjoints;
        backprop(frame,sample.i,returns[sample.step]);
        adjoints=frame.grad;
      }
      scratch.grad=adjoints;
      for(const sample of kept)if(sample.frame)pool.put(sample.frame,budget,settings.samples);
    }
  };
  const result=episode(stepCall,w,seed,settings.cfg,{...settings,train,record,agent,rewardRules});
  return {...result,decisions,samples:full?choices.length:kept.length,...(measure?{engineMs,rolloutMs:performance.now()-started}:{})};
}
export function commit(state,rows,gradient){
  applyAdam(state.model.w,state.opt,gradient,rows.reduce((n,row)=>n+row.samples,0),state.settings.lr);
  for(const row of rows)logTraining(state.progress,++state.seq,row);
}
export function run(call,state,options={}){
  const {train=true,seed=train?state.seq*2+1:800000}=options;
  const gradient=train?new Float64Array(state.model.w.length):null;
  const result=rollout(call,state.model,state.settings,seed,{...options,train,gradient});
  if(train)commit(state,[result],gradient);
  return result;
}

export function checkpointHeader(state){
  const {L}=state.model;
  return {v:4,model:L.shape?MODEL2:MODEL,...(L.shape?{shape:{...L.shape}}:{}),
    d:L.d,seq:state.seq,updates:state.opt.t,settings:{...state.settings}};
}
export function save(state){
  const {opt,model,progress}=state;
  return {...checkpointHeader(state),progress:structuredClone(progress),weights:toBlob(model.w),
    adam:{m:toBlob(opt.m),v:toBlob(opt.v),t:opt.t}};
}
export function load(checkpoint){
  if(checkpoint?.v!==4||![MODEL,MODEL2].includes(checkpoint.model)||!checkpoint.settings||!checkpoint.adam){
    throw Error('不是兼容的 v4 检查点');
  }
  const {model,d,shape,settings,seq,updates,adam,weights,progress}=checkpoint,legacy=model===MODEL;
  if(legacy?![32,64].includes(d)||shape!=null:!shape||shape.d!==d)throw Error('v4 检查点结构不完整');
  const state=fresh({samples:32,...settings,d,shape:legacy?undefined:shape});
  state.seq=integer(seq,0,1e9);
  state.opt.t=integer(adam.t,+(seq>0),seq);
  if(state.opt.t!==(updates===undefined?seq:updates))throw Error('v4 更新计数不一致');
  state.progress=restoreProgress(progress,state.seq);
  readBlob(weights,state.model.w);readBlob(adam.m,state.opt.m);readBlob(adam.v,state.opt.v,true);
  return state;
}
