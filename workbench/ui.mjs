import {model} from '../model-binding.mjs';
import {nextAuto} from '../autosave.mjs';
import {bindRecipeSteppers} from '../recipe-stepper.mjs';
import {drawCurve,drawTrainTrace} from './curve.mjs';
import {rewardEditor} from './reward-editor.mjs';
import {renderStep} from './replay.mjs';
import {endingName} from './game-zh.mjs';

const $=id=>document.getElementById(id);
const run=new URLSearchParams(location.search).get('run')??'default';
const worker=new Worker('/workbench/worker.mjs?'+new URLSearchParams({run}),{type:'module'});
const shapeKeys=model.shapeGroups.flatMap(group=>group.fields.map(field=>field.key));
const presetMap=new Map(model.presets.map(preset=>[preset.key,preset.shape]));

$('modelTag').textContent=`当前模型 · ${model.label}`;
$('runName').value=run;
$('runDirectory').textContent=`存档目录：${model.runDirPrefix}${run}/`;

// The launcher's port changes on every start. Remember the actual visible
// experiment on the server, not the editable form or a port-scoped browser key.
async function rememberRun(){
  if(document.hidden)return;
  try{
    const response=await fetch(`${model.apiBase}/last-run`,{
      method:'POST',headers:{'Content-Type':'application/json','X-Reward-Lab':'v4-last-run'},
      body:JSON.stringify({run}),keepalive:true
    });
    if(!response.ok)throw Error('HTTP '+response.status);
    $('runMemoryWarning').hidden=true;
  }catch{$('runMemoryWarning').hidden=false}
}
document.addEventListener('visibilitychange',rememberRun);
window.addEventListener('focus',rememberRun);
rememberRun();

let busy=false,loop=false,seq=0,valid=false,savePending=false,replaySet=null,shownReplay=null;
let progress=model.progress.emptyProgress(),timings=[];
const replayNodes={move:$('move'),scene:$('replayScene'),actions:$('replayActions'),count:$('actionCount')};

// Build model preset options & parameter inputs purely from the model binding.
for(const preset of model.presets)$('preset').add(new Option(preset.label,preset.key));
const customOption=new Option('自定义','custom');customOption.disabled=true;$('preset').add(customOption);

for(const group of model.shapeGroups){
  const box=document.createElement('fieldset'),legend=document.createElement('legend');
  legend.textContent=group.title;box.append(legend);
  const grid=document.createElement('div');grid.className='grid';grid.id=group.id;
  for(const field of group.fields){
    const label=document.createElement('label'),input=document.createElement('input');
    input.id=field.key;input.type='number';input.min=field.min;input.max=field.max;input.step=1;
    input.oninput=preview;
    label.append(field.label,input);grid.append(label);
  }
  box.append(grid);$('modelGroups').append(box);
}

bindRecipeSteppers($('trainingFields'));

const editor=rewardEditor(model.rewards,buttons,(cfg,display)=>{
  if(!seq||confirm('应用新奖励配方并重置近期轨迹？模型与优化器保留。')){
    send('reward-settings',{cfg,display});
  }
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
const finiteField=id=>Number.isFinite($(id).valueAsNumber)&&$(id).validity.valid;

function buttons(){
  const locked=busy||loop;
  editor.buttons(locked||savePending);
  for(const id of ['one','go','eval','refreshLatest'])$(id).disabled=locked||savePending;
  for(const id of ['save','load','loadLatest'])$(id).disabled=locked;
  $('fresh').disabled=!valid||locked;$('stop').disabled=!loop;
  const trainingOK=integerField('ascension')&&integerField('cap')&&finiteField('lr')&&finiteField('gamma');
  const sampling=$('updateMode').value==='sample';
  $('sampleLimit').disabled=!sampling;
  $('applyTraining').disabled=locked||savePending||!trainingOK||(sampling&&!integerField('sampleLimit'));
  $('applyLatest').disabled=locked||savePending||!integerField('latestEvery');
  $('applyVerify').disabled=locked||savePending||!integerField('verifyEvery')||!integerField('verifyCount');
  $('applyPerf').disabled=locked||savePending||!integerField('workers')||!integerField('minibatch');
  $('retrySave').hidden=!savePending;$('retrySave').disabled=locked||!savePending;
  replayButtons();
}

function send(op,params={}){busy=true;buttons();worker.postMessage({op,...params})}
function draft(){return Object.fromEntries(shapeKeys.map(key=>[key,$(key).valueAsNumber]))}

function preview(){
  const shape=draft();
  const matched=model.presets.find(p=>shapeKeys.every(k=>p.shape[k]===shape[k]));
  $('preset').value=matched?matched.key:'custom';
  try{
    const info=model.previewShape(shape);
    valid=true;
    $('preview').textContent=info.text;
  }catch(e){valid=false;$('preview').textContent=e.message}
  $('preview').classList.toggle('bad',!valid);buttons();
}
function setDraft(shape){for(const key of shapeKeys)$(key).value=shape[key];preview()}
$('preset').onchange=()=>{const shape=presetMap.get($('preset').value);if(shape)setDraft(shape)};
setDraft(model.defaultShape);

const confirmReplace=()=>!seq&&!savePending||confirm('替换当前模型？未保存进度将丢失。');
$('fresh').onclick=()=>{
  if(valid&&confirmReplace())send('fresh',{settings:{shape:draft()}});
};
$('one').onclick=()=>send('train');
$('go').onclick=()=>{loop=true;send('train',{batched:true})};
$('stop').onclick=()=>{loop=false;buttons()};
$('eval').onclick=()=>{send('eval');$('evalResult').textContent='正在验证…'};
$('applyTraining').onclick=()=>send('training-settings',{settings:{
  ascension:$('ascension').valueAsNumber,
  cap:$('cap').valueAsNumber,
  lr:$('lr').valueAsNumber,
  gamma:$('gamma').valueAsNumber,
  samples:$('updateMode').value==='full'?0:$('sampleLimit').valueAsNumber
}});
$('updateMode').onchange=buttons;
for(const id of ['ascension','cap','lr','gamma','sampleLimit','latestEvery','verifyEvery','verifyCount','workers','minibatch']){
  $(id).oninput=buttons;
}
$('applyLatest').onclick=()=>send('latest-settings',{every:$('latestEvery').valueAsNumber});
$('refreshLatest').onclick=()=>{
  if(confirm(`覆盖实验「${run}」的 latest（第 ${seq} 局）？`))send('refresh-latest');
};
$('applyVerify').onclick=()=>send('verify-settings',{
  every:$('verifyEvery').valueAsNumber,count:$('verifyCount').valueAsNumber
});
$('applyPerf').onclick=()=>send('performance',{performance:{
  workers:$('workers').valueAsNumber,minibatch:$('minibatch').valueAsNumber
}});
$('save').onclick=()=>send('save');$('retrySave').onclick=()=>send('retry');
$('load').onclick=()=>$('file').click();
$('loadLatest').onclick=()=>{if(confirmReplace())send('load-latest')};
$('file').onchange=async()=>{
  const file=$('file').files[0];$('file').value='';
  if(!file||busy||loop||!confirmReplace())return;
  busy=true;buttons();
  try{send('load',{ck:JSON.parse(await file.text())})}
  catch(e){busy=false;buttons();$('status').textContent=e.message}
};

function replayButtons(){
  const n=shownReplay?.log.length??0,i=+$('step').value,locked=busy||loop;
  $('replaySeed').disabled=locked||!replaySet;
  $('step').disabled=locked||n<2;
  $('stepPrev').disabled=locked||i<1;
  $('stepNext').disabled=locked||i+1>=n;
}
function showStep(){
  const log=shownReplay?.log??[],i=+$('step').value;
  renderStep(replayNodes,log[i],i,log.length);
  $('step').setAttribute('aria-valuetext',log.length?'第 '+(i+1)+' / '+log.length+' 步':'无决策');
  replayButtons();
}
function replayNotice(text='',bad=false){
  const node=$('replayNotice');
  node.hidden=!text;node.textContent=text;node.classList.toggle('bad',bad);
}
function showReplay(replay,newSet){
  if(newSet){
    replaySet=newSet;
    $('replaySeed').replaceChildren(...newSet.seeds.map((r,i)=>new Option(
      `${r.seed} · 第 ${r.floor} 层 · ${endingName(r.stop)}`,i
    )));
  }
  shownReplay=replay;
  const row=replaySet.seeds[replay.index];
  $('review').hidden=false;$('replaySeed').value=replay.index;
  $('replayWhen').textContent=`训练 ${replaySet.seq} 局时 · 固定验证 ${replaySet.seeds.length} 个种子 · `+
    `A${replaySet.ascension} · ${row.steps} 步 · 奖励 ${row.total.toFixed(2)}`;
  $('step').max=Math.max(0,replay.log.length-1);$('step').value=0;
  replayNotice();showStep();
}
function clearReplay(){
  replaySet=shownReplay=null;
  $('review').hidden=true;$('replaySeed').replaceChildren();
  replayNotice();showStep();
}
$('replaySeed').onchange=()=>{
  const index=+$('replaySeed').value;
  if(!replaySet||index===shownReplay?.index)return;
  replayNotice('正在用该次验证的模型生成回看…');
  send('replay',{index,id:replaySet.id});
};
$('step').oninput=showStep;
$('stepPrev').onclick=()=>{$('step').stepDown();showStep()};
$('stepNext').onclick=()=>{$('step').stepUp();showStep()};

function plotTraining(){drawTrainTrace($('trainCurve'),$('trainTraceInfo'),progress.trainTrace,seq,$('trainMetric').value)}
function plotValidation(){
  const rows=progress.validation.filter(row=>row.n===progress.verifyCount);
  drawCurve($('valCurve'),$('valTraceInfo'),rows,$('valMetric').value,true);
  $('valTraceInfo').textContent+=`（${progress.verifyCount} 种子）`;
}
$('trainMetric').onchange=plotTraining;$('valMetric').onchange=plotValidation;

function speedSummary(){
  if(!timings.length)return '训练速度：等待完成训练批次';
  let episodes=0,steps=0,ms=0;
  for(const item of timings){episodes+=item.episodes;steps+=item.steps;ms+=item.ms}
  if(ms<=0)return '训练速度：等待完成训练批次';
  const last=timings.at(-1);
  return `训练速度：${Math.round(1000*steps/ms)} 步/秒 · ${(60000*episodes/ms).toFixed(1)} 局/分 · `+
    `均长 ${Math.round(steps/episodes)} 步/局（最近 ${episodes} 局，${last.workers} 路）`;
}

worker.onmessage=({data:r})=>{
  busy=false;
  if(r.op==='replay'){
    if(r.error){$('replaySeed').value=shownReplay?.index??0;replayNotice(r.error,true)}
    else showReplay(r.replay);
    buttons();return;
  }
  if(r.error){loop=false;$(r.op==='eval'?'evalResult':'status').textContent=r.error;buttons();return}
  const reset=['fresh','load','load-latest'].includes(r.op);
  const historyReset=reset||r.rewardChanged||r.trainingChanged;
  if(reset||r.op==='performance'||r.op==='training-settings')timings=[];
  if(r.timing){timings.push(r.timing);if(timings.length>16)timings.shift()}
  seq=r.seq;progress=r.progress;savePending=!!r.saveError;
  if(reset||r.op==='info'||r.op==='reward-settings')editor.sync(r.s.cfg,r.rewardDefault);
  if(r.bill||historyReset||r.op==='info')editor.bill(r.bill);
  const diskWarning=savePending?`保存失败：${r.saveError}。训练已暂停，可重试或导出。`:'';
  const warning=[r.warning,diskWarning].filter(Boolean).join('\n');
  if(warning)loop=false;
  $('saveWarning').textContent=warning;$('saveWarning').hidden=!warning;
  if(r.replaySet)showReplay(r.replay,r.replaySet);
  else if(historyReset)clearReplay();
  if(r.op==='load'||r.op==='load-latest'||r.op==='info'){
    setDraft(r.shape??model.defaultShape);
  }
  if(reset||r.op==='info'||r.op==='training-settings'){
    $('ascension').value=r.s.ascension;$('cap').value=r.s.cap;
    $('lr').value=r.s.lr;$('gamma').value=r.s.gamma;
    $('updateMode').value=r.s.samples===0?'full':'sample';
    $('sampleLimit').value=r.s.samples||32;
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
  $('perfState').textContent=`${effective} / 每批 ${r.s.minibatch} 局 · 已更新 ${r.updates} 次`+
    (r.laneWarning?'\n'+r.laneWarning:'');
  $('speed').textContent=speedSummary();
  const ev=progress.validation.at(-1);
  $('evalResult').textContent=ev?`第 ${ev.seq} 局 · 固定 ${ev.n} 局：均层 ${ev.floor.toFixed(2)} · `+
    `均奖 ${ev.reward.toFixed(2)} · 碎心 ${ev.wins}/${ev.n}`:'尚未验证';
  $('evalSchedule').textContent=progress.verifyEvery?`下次自动验证：第 ${nextAuto(seq,progress.verifyEvery)} 局`:
    '自动验证已关闭（仅手动验证）';
  const nextLatest=nextAuto(seq,progress.latestEvery);
  $('latestState').textContent=(r.latest?`磁盘 latest：第 ${r.latest.seq} 局 · ${r.latest.file}\n`:'')+
    (nextLatest===null?'仅手动刷新 latest':`下次刷新：第 ${nextLatest} 局`);
  $('bestState').textContent=r.best?`${r.best.updated?'已更新':'保留'} best：第 ${r.best.bestSeq} 局 · `+
    `均奖 ${r.best.score.toFixed(2)} · ${r.best.file}`:'等待固定验证';
  if(historyReset||r.op==='train'||r.op==='info')plotTraining();
  if(historyReset||r.replaySet||r.op==='info'||r.op==='verify-settings')plotValidation();
  if(r.ck){
    const link=document.createElement('a');
    const url=URL.createObjectURL(new Blob([JSON.stringify(r.ck)],{type:'application/json'}));
    link.href=url;link.download=model.exportPrefix+seq+'.json';link.click();
    setTimeout(()=>URL.revokeObjectURL(url),2000);
  }
  $('activeShape').textContent=model.describeShape(r.shape);
  if(['fresh','training-settings','reward-settings','performance','latest-settings','verify-settings'].includes(r.op)){
    $('defaultStatus').textContent='已保存为启动默认配置';$('defaultStatus').hidden=false;
  }
  $('status').textContent=`${model.label} · ${r.n.toLocaleString()} 参数 · A${r.s.ascension} · `+
    `上限 ${r.s.cap} 步 · η=${r.s.lr} · γ=${r.s.gamma} · 已训练 ${seq} 局`+(r.msg?`\n${r.msg}`:'');
  if(loop)send('train',{batched:true});else buttons();
};
worker.onerror=e=>{loop=false;$('status').textContent='Worker 错误：'+e.message;busy=true;buttons()};
send('info');
