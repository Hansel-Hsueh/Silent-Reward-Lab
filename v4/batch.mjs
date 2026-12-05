import {runLocal} from '../rollouts.mjs';
import {LaneUnavailable} from '../episode-pool.mjs';
import {nextAuto} from '../autosave.mjs';
import {FIXED_SEED} from './progress.mjs';
import {BINS,E} from './model.mjs';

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
  Object.assign(job.options,{frameBytes:Math.floor(192*1024*1024/width),simd});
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
