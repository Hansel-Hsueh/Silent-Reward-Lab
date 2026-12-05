import {runLocal} from '../rollouts.mjs';
import {LaneUnavailable} from '../episode-pool.mjs';
import {nextAuto} from '../autosave.mjs';
import {FIXED_SEED} from './progress.mjs';
import {BINS,E} from './model.mjs';
import {trimLocalFrames} from './train.mjs';
import {hostPoolMiB,laneBudgets,BASE_FRAME_BYTES} from './frame-budget.mjs';

const lastChildLimit=new WeakMap();
async function frameLimit(call,pool,workers,width,state,mode){
  if(mode!=='train')return BASE_FRAME_BYTES;
  const full=state.settings.samples===0;
  const {local,child}=laneBudgets(full?await hostPoolMiB():192,workers);
  const childLimit=full?child:Math.min(BASE_FRAME_BYTES,child);
  if(lastChildLimit.get(pool)>childLimit)pool.trim(0); // retire idle lanes when downsizing
  lastChildLimit.set(pool,childLimit);
  const localLimit=full?local:Math.min(BASE_FRAME_BYTES,local);
  trimLocalFrames(call,localLimit);
  return width<=1?localLimit:childLimit;
}

export function boundarySize(state){
  const {seq,settings,progress}=state;
  const latest=nextAuto(seq,progress.latestEvery)??Infinity;
  const validation=nextAuto(seq,progress.verifyEvery)??Infinity;
  return Math.min(settings.minibatch,latest-seq,validation-seq);
}
export function jobFor(state,mode,measure=false){
  const {model:{L,w},seq,settings}=state;
  const sparse=mode==='train'?{bins:L.shape?.bins??BINS,width:L.e??E}:undefined;
  return {arch:4,mode,w,seq,sparse,options:{d:L.d,shape:L.shape,settings,seed:FIXED_SEED,measure}};
}
export async function play(call,module,pool,state,mode,count,workers,measure=false,{recover=false,simd=true}={}){
  const job=jobFor(state,mode,measure),width=Math.min(workers,count);
  Object.assign(job.options,{frameBytes:await frameLimit(call,pool,workers,width,state,mode),simd});
  // One episode per block. Reduction order depends only on the seed index.
  if(width<=1)return runLocal(call,job,count,1);
  try{return await pool.run(module,job,count,1,width)}
  catch(error){
    if(!recover||!(error instanceof LaneUnavailable))throw error;
    // pool.run has terminated all lanes. No gradient/episode has been committed.
    const result=runLocal(call,job,count,1);
    return {...result,fallback:error.message};
  }
}
