export const MAX_WORKERS=16,MAX_MINIBATCH=64,DEFAULT_MINIBATCH=8;
export const defaultWorkers=(hardware,available=true)=>available?Math.min(8,hardware||2):1;
export function workerCount(n=1){
 if(!Number.isInteger(n)||n<1||n>MAX_WORKERS)throw Error('并行路数须为 1–16 的整数');
 return n;
}
export function batchSize(n=1){
 if(!Number.isInteger(n)||n<1||n>MAX_MINIBATCH)throw Error('每次更新的局数须为 1–64 的整数');
 return n;
}
export function checkUpdates(n,seq){
 if(!Number.isSafeInteger(n)||n<+(seq>0)||n>seq)throw Error('检查点中的更新次数无效');
 return n;
}
// Block seams depend only on the minibatch length, never on the scheduler or number of workers.
export const trainStride=n=>Math.ceil(n/32);
export const nextBatchSize=(n,seq,stopAt,saveAt,validateAt)=>Math.min(n,stopAt-seq,(saveAt??Infinity)-seq,validateAt-seq);
