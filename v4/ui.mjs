import {fields,layoutNew,estimateStep,presets,standard} from './shape.mjs';
import {nextAuto} from '../autosave.mjs';
import {emptyProgress} from './progress.mjs';
import {drawCurve} from './curve.mjs';
import {rewardEditor} from './reward-editor.mjs';

const $=id=>document.getElementById(id);
const run=new URLSearchParams(location.search).get('run')??'default';
const worker=new Worker('/v4/worker.mjs?'+new URLSearchParams({run}),{type:'module'});
$('runName').value=run;
$('runDirectory').textContent=`当前自动存档目录：checkpoints/v4/rl/${run}/`;
let busy=false,loop=false,seq=0,valid=false,log=[],savePending=false,progress=emptyProgress();

const editor=rewardEditor(buttons,(cfg,display)=>{
  if(!seq||confirm('应用新配方并重新记录近期轨迹？模型、训练局数与 Adam 不变。'))send('reward-settings',{cfg,display});
});

function page(){
  const hash=location.hash.slice(1),key=['model','train','eval','rewards'].includes(hash)?hash:'model';
  for(const el of document.querySelectorAll('[data-page]'))el.hidden=el.dataset.page!==key;
  for(const link of document.querySelectorAll('nav a')){
    if(link.hash==='#'+key)link.setAttribute('aria-current','page');else link.removeAttribute('aria-current');
  }
}
addEventListener('hashchange',page);page();
const integerField=id=>Number.isInteger($(id).valueAsNumber)&&$(id).validity.valid;
function buttons(){
  const locked=busy||loop;
  editor.buttons(locked||savePending);
  for(const id of ['one','go','eval','refreshLatest'])$(id).disabled=locked||savePending;
  for(const id of ['save','load','loadLatest'])$(id).disabled=locked;
  $('fresh').disabled=!valid||locked;$('stop').disabled=!loop;
  $('applyLatest').disabled=locked||savePending||!integerField('latestEvery');
  $('applyVerify').disabled=locked||savePending||!integerField('verifyEvery')||!integerField('verifyCount');
  $('applyPerf').disabled=locked||savePending||!integerField('workers')||!integerField('minibatch');
  $('retrySave').hidden=!savePending;$('retrySave').disabled=locked||!savePending;
}
function send(op,params={}){busy=true;buttons();worker.postMessage({op,...params})}
for(const [id,[name,min,max]] of Object.entries(fields)){
  const label=document.createElement('label'),input=document.createElement('input');
  input.id=id;input.type='number';input.min=min;input.max=max;input.step=1;input.oninput=preview;
  label.append(name,input);$(['h','branchDepth','branchHeads'].includes(id)?'branches':'trunk').append(label);
}
function draft(){return Object.fromEntries(Object.keys(fields).map(key=>[key,$(key).valueAsNumber]))}
function preview(){
  const shape=draft();
  $('preset').value=Object.keys(presets).find(key=>Object.keys(shape).every(f=>presets[key][f]===shape[f]))??'custom';
  try{
    const L=layoutNew(shape);
    if(!integerField('ascension')||!integerField('cap'))throw Error('难度或步数上限无效');
    const cost=(estimateStep(shape)/1e6).toFixed(2);
    valid=true;
    $('preview').textContent=`新模型：${L.size.toLocaleString()} 参数；主干每头 ${shape.d/shape.heads} 维，`+
      `分支每头 ${shape.h/shape.branchHeads} 维；参考场景（80 对象 / 12 动作）约 ${cost}M 次乘加/步。`;
  }catch(e){valid=false;$('preview').textContent=e.message}
  $('preview').classList.toggle('bad',!valid);buttons();
}
function setDraft(shape){for(const key of Object.keys(fields))$(key).value=shape[key];preview()}
$('preset').onchange=()=>setDraft(presets[$('preset').value]);
$('ascension').oninput=$('cap').oninput=preview;setDraft(standard);
const confirmReplace=()=>!seq&&!savePending||confirm('替换当前模型？尚未保存的训练进度将丢失。');
$('fresh').onclick=()=>{
  if(valid&&confirmReplace())send('fresh',{settings:{
    shape:draft(),ascension:$('ascension').valueAsNumber,cap:$('cap').valueAsNumber
  }});
};
$('one').onclick=()=>send('train');
$('go').onclick=()=>{loop=true;send('train',{batched:true})};
$('stop').onclick=()=>{loop=false;buttons()};
$('eval').onclick=()=>{send('eval');$('evalResult').textContent='正在验证…'};
for(const id of ['latestEvery','verifyEvery','verifyCount','workers','minibatch'])$(id).oninput=buttons;
$('applyLatest').onclick=()=>send('latest-settings',{every:$('latestEvery').valueAsNumber});
$('refreshLatest').onclick=()=>{
  if(confirm(`用当前第 ${seq} 局的模型覆盖实验「${run}」的 latest？`))send('refresh-latest');
};
$('applyVerify').onclick=()=>send('verify-settings',{
  every:$('verifyEvery').valueAsNumber,count:$('verifyCount').valueAsNumber
});
$('applyPerf').onclick=()=>send('performance',{performance:{
  workers:$('workers').valueAsNumber,minibatch:$('minibatch').valueAsNumber
}});
$('save').onclick=()=>send('save');$('retrySave').onclick=()=>send('retry');
$('load').onclick=()=>$('file').click();$('loadLatest').onclick=()=>{if(confirmReplace())send('load-latest')};
$('file').onchange=async()=>{
  const file=$('file').files[0];$('file').value='';
  if(!file||busy||loop||!confirmReplace())return;
  busy=true;buttons();
  try{send('load',{ck:JSON.parse(await file.text())})}
  catch(e){busy=false;buttons();$('status').textContent=e.message}
};
function showStep(){
  const i=+$('step').value,row=log[i];
  if(!row)return;
  $('move').textContent=`第 ${i+1} / ${log.length} 步，第 ${row.floor} 层，`+
    `${row.branch==='combat'?'战斗':'经营'}：${row.action}（策略概率 ${(row.prob*100).toFixed(1)}%）；`+
    `局面估值 ${row.value.toFixed(3)}，当步奖励 ${row.r.toFixed(3)}`;
}
$('step').oninput=showStep;
function plotTraining(){drawCurve($('trainCurve'),$('trainTraceInfo'),progress.train,$('trainMetric').value)}
function plotValidation(){
  const rows=progress.validation.filter(row=>row.n===progress.verifyCount);
  drawCurve($('valCurve'),$('valTraceInfo'),rows,$('valMetric').value,true);
  $('valTraceInfo').textContent+=`（${progress.verifyCount} 个固定种子）`;
}
$('trainMetric').onchange=plotTraining;$('valMetric').onchange=plotValidation;

worker.onmessage=({data:r})=>{
  busy=false;
  if(r.error){loop=false;$(r.op==='eval'?'evalResult':'status').textContent=r.error;buttons();return}
  const reset=['fresh','load','load-latest'].includes(r.op);
  const rewardReset=reset||r.rewardChanged;
  seq=r.seq;progress=r.progress;savePending=!!r.saveError;
  if(reset||r.op==='info'||r.op==='reward-settings')editor.sync(r.s.cfg,r.rewardDefault);
  if(r.bill||rewardReset||r.op==='info')editor.bill(r.bill);
  const diskWarning=savePending?`保存失败：${r.saveError}。训练已暂停，可重试或手动导出。`:'';
  const warning=[r.warning,diskWarning].filter(Boolean).join('\n');
  if(warning)loop=false;
  $('saveWarning').textContent=warning;$('saveWarning').hidden=!warning;
  if(r.replay){
    log=r.replay;$('review').hidden=!log.length;$('step').max=Math.max(0,log.length-1);$('step').value=0;
    $('replayWhen').textContent=`训练 ${seq} 局时的验证`;showStep();
  }else if(rewardReset){$('review').hidden=true;log=[]}
  if(r.op==='load'||r.op==='load-latest'||r.op==='info'){
    $('ascension').value=r.s.ascension;$('cap').value=r.s.cap;setDraft(r.shape??standard);
  }
  if(reset||r.op==='info'||r.op==='latest-settings')$('latestEvery').value=progress.latestEvery;
  if(reset||r.op==='info'||r.op==='verify-settings'){
    $('verifyEvery').value=progress.verifyEvery;$('verifyCount').value=progress.verifyCount;
    $('eval').textContent=`固定 ${progress.verifyCount} 种子验证`;
  }
  if(reset||r.op==='info'||r.op==='performance'){
    $('workers').value=r.workers;$('minibatch').value=r.s.minibatch;
  }
  const effective=r.laneWarning?`单路（配置 ${r.workers} 路）`:`${r.workers} 路`;
  $('perfState').textContent=`当前 ${effective} / 每批 ${r.s.minibatch} 局 · 已更新 ${r.updates} 次`+
    (r.laneWarning?'\n'+r.laneWarning:'');
  const ev=progress.validation.at(-1);
  $('evalResult').textContent=ev?`第 ${ev.seq} 局 · 固定 ${ev.n} 局：平均层数 ${ev.floor.toFixed(2)}，`+
    `平均奖励 ${ev.reward.toFixed(2)}，碎心 ${ev.wins}/${ev.n}`:'尚未验证';
  $('evalSchedule').textContent=progress.verifyEvery?`下次自动验证：第 ${nextAuto(seq,progress.verifyEvery)} 局`:
    '自动验证已关闭（仅手动验证）';
  const nextLatest=nextAuto(seq,progress.latestEvery);
  $('latestState').textContent=(r.latest?`磁盘 latest：第 ${r.latest.seq} 局 · ${r.latest.file}\n`:'')+
    (nextLatest===null?'仅手动刷新 latest':`下次刷新：第 ${nextLatest} 局`);
  $('bestState').textContent=r.best?`${r.best.updated?'已更新':'保留'} best：第 ${r.best.bestSeq} 局，`+
    `均奖 ${r.best.score.toFixed(2)} · ${r.best.file}`:'固定验证后比较磁盘上的同口径 best';
  if(rewardReset||r.op==='train'||r.op==='info')plotTraining();
  if(rewardReset||r.replay||r.op==='info'||r.op==='verify-settings')plotValidation();
  if(r.ck){
    const link=document.createElement('a');
    const url=URL.createObjectURL(new Blob([JSON.stringify(r.ck)],{type:'application/json'}));
    link.href=url;link.download='silent-v4-'+seq+'.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  const shape=r.shape;
  $('activeShape').textContent=shape?`主干 ${shape.d} 维 × ${shape.depth} 轮 / ${shape.heads} 头 · `+
    `${shape.slots} 个摘要 · FFN ${shape.ff} · 两分支各 ${shape.h} 维 × ${shape.branchDepth} 层 / `+
    `${shape.branchHeads} 头 · 特征 ${shape.bins} × ${shape.e}`:'早期 v4：单头共享摘要，按旧架构续训。';
  if(['fresh','reward-settings','performance','latest-settings','verify-settings'].includes(r.op)){
    $('defaultStatus').textContent='已应用并保存为以后启动的默认配置。';
  }
  $('status').textContent=`v4 · ${r.n.toLocaleString()} 参数 / A${r.s.ascension} / 上限 ${r.s.cap} 步 / `+
    `已训练 ${seq} 局\n${r.msg}`;
  if(loop)send('train',{batched:true});else buttons();
};
worker.onerror=e=>{loop=false;$('status').textContent='Worker 错误：'+e.message;busy=true;buttons()};
send('info');
