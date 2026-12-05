// Frame TypedArray capacities only. Weights, WASM/JS scratch and observations
// are separate. This is a per-workbench allowance, not system-wide accounting.
export const MiB=1024*1024, BASE_FRAME_BYTES=24*MiB, MAX_FRAME_BYTES=96*MiB;
const BASE_POOL=192, tiers=[0,48,96,192,384,768];
export function laneBudgets(poolMiB,workers){
  if(!tiers.includes(poolMiB)||!Number.isInteger(workers)||workers<1||workers>16)throw Error('invalid frame budget');
  const total=poolMiB*MiB,limit=poolMiB<=BASE_POOL?BASE_FRAME_BYTES:MAX_FRAME_BYTES;
  // Even with child workers a batch of one runs in the coordinator. Reserve
  // its idle pool too; short boundary batches must not enlarge the other lanes.
  const local=workers===1?Math.min(limit,total):Math.min(BASE_FRAME_BYTES,Math.floor(total/(workers+1)));
  const child=workers===1?0:Math.min(limit,Math.floor((total-local)/workers));
  return {local,child};
}

let nextCheck=0,pending;
export async function hostPoolMiB(){
  if(typeof location==='undefined'||!/^https?:$/.test(location.protocol))return BASE_POOL;
  if(!pending||performance.now()>=nextCheck){
    nextCheck=performance.now()+30_000;
    pending=(async()=>{
      try{
        const r=await fetch('/api/v4/frame-budget',{headers:{'X-Reward-Lab':'v4-frame-budget'},signal:AbortSignal.timeout(1000)});
        if(r.ok){
          const {poolMiB}=await r.json();if(tiers.includes(poolMiB))return poolMiB;
        }
      }catch{} // Older or unavailable service: do not prevent training.
      return BASE_POOL;
    })();
  }
  return pending;
}
