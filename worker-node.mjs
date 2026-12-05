// Node adapter for the same worker protocol used by the browser. Only used by tests/benchmarks.
import {isMainThread,parentPort,workerData,Worker as Thread} from 'node:worker_threads';
import {readFileSync} from 'node:fs';

export class WorkerAdapter {
 constructor(url){
  this.thread=new Thread(new URL(import.meta.url),{workerData:String(url)});
  this.thread.on('message',data=>this.onmessage?.({data}));
  this.thread.on('error',err=>this.onerror?.(err));
  this.thread.on('messageerror',err=>this.onmessageerror?.(err));
 }
 postMessage(data,transfer){this.thread.postMessage(data,transfer)}
 terminate(){return this.thread.terminate()}
}
if(!isMainThread){
 globalThis.Worker=WorkerAdapter;
 globalThis.onmessage=null;
 globalThis.postMessage=(data,transfer)=>parentPort.postMessage(data,transfer);
 globalThis.fetch=async path=>new Response(readFileSync(new URL(path,import.meta.url)));
 await import(workerData);
 parentPort.on('message',data=>globalThis.onmessage({data}));
}


