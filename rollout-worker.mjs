// Minimal bootstrap: report import/WASM startup failures rather than an opaque
// ErrorEvent from a static dependency. A bad rollout is NOT an availability error.
let dependencies,ctx,call;
async function initialize(message){
  dependencies??=Promise.all([import('./engine.mjs'),import('./rollouts.mjs')]);
  const [{engine}]=await dependencies;
  if(!call){
    call=await engine(message.module);
    postMessage({online:true}); // Dependencies loaded and WASM instantiated; stop the startup watchdog.
  }
  ctx=message.ctx;
}
onmessage=async({data:message})=>{
  if(message.ctx){
    try{await initialize(message)}
    catch(error){
      postMessage({error:'初始化并行模拟器失败：'+error.message,unavailable:true});return;
    }
  }
  try{
    const [, {playBlock}]=await dependencies;
    const {start,count,gradient,dirty}=message;
    const rows=playBlock(call,ctx,start,count,gradient,dirty);
    const transfer=gradient?[gradient.buffer]:[];
    if(dirty)transfer.push(dirty.buffer);
    postMessage({rows,gradient,dirty},transfer);
  }catch(error){postMessage({error:String(error)})}
};
