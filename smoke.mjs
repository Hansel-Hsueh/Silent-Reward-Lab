// V4 browser integration: all settings and checkpoints stay in a temporary directory.
import {checkV4} from './smoke-v4.mjs';
import {checkWorkers} from './smoke-workers.mjs';
import {spawn} from 'node:child_process';
import {mkdtempSync,rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
const blocked=process.argv.includes('--worker-failure');
const dir=mkdtempSync(join(tmpdir(),'silent-qa-'));
function testServer(dir){
 const program=[
  'from start import *','import sys','root=Path(sys.argv[1])',
  "Handler.v4_dir=root/'checkpoints'/'v4'","Handler.defaults_path=root/'v4-defaults.json'",
  blocked?"FILES.pop('/rollout-worker.mjs')":'pass',
  "s=ThreadingHTTPServer(('127.0.0.1',0),Handler)",'print(s.server_port)','s.serve_forever()'
 ].join(';');
 const py=spawn('python',['-u','-B','-c',program,dir],{stdio:['ignore','pipe','ignore']});
 const port=new Promise((resolve,reject)=>{
  py.stdout.once('data',x=>resolve(+String(x).trim()));py.once('error',reject);
  py.once('exit',code=>reject(Error('Python test server exited: '+code)));
 });
 return {py,port};
}
let chrome,ws;
const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
const server=testServer(dir),py=server.py;
try{
 const port=await server.port,url=`http://127.0.0.1:${port}/`;
 chrome=spawn('C:/Program Files/Google/Chrome/Application/chrome.exe',[
  '--headless','--disable-gpu','--disable-background-networking','--remote-debugging-port=0',
  `--user-data-dir=${dir}`,url
 ],{stdio:['ignore','ignore','pipe']});
 const dbg=await new Promise((resolve,reject)=>{
  let buffer='';
  const timeout=setTimeout(()=>reject(Error('Chrome DevTools startup timed out')),15000);
  chrome.stderr.on('data',d=>{
   buffer=(buffer+d).slice(-2048);
   const match=buffer.match(/DevTools listening on ws:\/\/127\.0\.0\.1:(\d+)/);
   if(match){clearTimeout(timeout);resolve(match[1])}
  });
  chrome.once('error',e=>{clearTimeout(timeout);reject(e)});
  chrome.once('exit',code=>{clearTimeout(timeout);reject(Error('Chrome exited: '+code+' '+buffer))});
 });
 let target;
 for(let i=0;i<100&&!target;i++){
  const pages=await(await fetch(`http://127.0.0.1:${dbg}/json`)).json();
  target=pages.find(p=>p.type==='page'&&p.url===url);
  if(!target)await wait(100);
 }
 if(!target)throw Error('Chrome did not open '+url);
 ws=new WebSocket(target.webSocketDebuggerUrl);
 await new Promise((resolve,reject)=>{
  const timeout=setTimeout(()=>reject(Error('Chrome WebSocket startup timed out')),10000);
  ws.onopen=()=>{clearTimeout(timeout);resolve()};ws.onerror=()=>{clearTimeout(timeout);reject(Error('CDP WebSocket'))};
 });
 let id=0;const callbacks=new Map();
 ws.onmessage=e=>{const msg=JSON.parse(e.data);callbacks.get(msg.id)?.(msg)};
 const call=(method,params)=>new Promise((resolve,reject)=>{
  const key=++id;
  const timeout=setTimeout(()=>{callbacks.delete(key);reject(Error('CDP timed out: '+method))},12000);
  callbacks.set(key,msg=>{clearTimeout(timeout);callbacks.delete(key);resolve(msg)});
  ws.send(JSON.stringify({id:key,method,params}));
 });
 const run=async expression=>{
  const msg=await call('Runtime.evaluate',{expression,returnByValue:true});
  if(msg.error||msg.result.exceptionDetails){
   throw Error(msg.error?.message??msg.result.exceptionDetails.exception.description);
  }
  return msg.result.result.value;
 };
 async function until(q){
 for(let i=0;i<150;i++){
  try{if(await run(q))return}catch(e){
   // COOP swaps the initial/previous page's execution context during navigation.
   if(!/Cannot find default execution context|Execution context was destroyed/.test(e.message))throw e;
  }
  await wait(150);
 }
 throw Error('timeout '+q+' '+await run('location.href+" "+document.querySelector("#status")?.textContent'));
}
 await until("document.querySelector('#status')?.textContent.replaceAll(',','').includes('204769 参数')");
 if(blocked||process.argv.includes('--workers'))await checkWorkers({call,run,until,dir,blocked});
 else await checkV4({call,run,until,dir});
}finally{
 ws?.close();chrome?.kill();py.kill();await wait(600);
 try{rmSync(dir,{recursive:true,force:true})}catch{}
}
