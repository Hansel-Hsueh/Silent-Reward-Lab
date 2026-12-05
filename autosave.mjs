// Boundaries are absolute completed training episodes, not elapsed time or validation runs.
export const DEFAULT_AUTO_EVERY=5000;
export function checkAutoEvery(n=DEFAULT_AUTO_EVERY){
  if(!Number.isSafeInteger(n)||n<0||n>1_000_000)throw Error('自动保存间隔须为 0–1000000 的整数，0 表示关闭');
  return n;
}
export const dueAuto=(seq,n)=>n>0&&seq>0&&seq%n===0;
export const nextAuto=(seq,n)=>n>0?(Math.floor(seq/n)+1)*n:null;

