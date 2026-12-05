import {checkLR} from '../policy.mjs';

export function discounted(rewards,gamma){
  let ret=0;
  for(let i=rewards.length-1;i>=0;i--){ret=rewards[i]+gamma*ret;rewards[i]=ret}
  return rewards;
}
export function applyAdam(w,opt,g,n,lr){
  lr=checkLR(lr);
  if(n<1||g.length!==w.length||opt.m.length!==w.length||opt.v.length!==w.length){
    throw Error('梯度或优化器尺寸不符');
  }
  let norm=0;
  for(let i=0;i<g.length;i++)norm+=g[i]*g[i];
  const scale=1/Math.max(1,n,Math.sqrt(norm)/3);
  opt.t++;
  const step=lr*(Math.sqrt(1-.999**opt.t)/(1-.9**opt.t));
  for(let i=0;i<g.length;i++){
    const delta=g[i]*scale;
    const m=opt.m[i]=.9*opt.m[i]+.1*delta,v=opt.v[i]=.999*opt.v[i]+.001*delta*delta;
    w[i]+=step*m/(Math.sqrt(v)+1e-8);
  }
  return {samples:n};
}
