import {defaultRecipe,labels,min,max,normalizeRecipe,rewardGroups} from './rewards.mjs';

import {bindRecipeSteppers} from '../recipe-stepper.mjs';

export function rewardEditor(onInput,onApply){
  const byId=id=>document.getElementById(id);
  const inputs=new Array(labels.length);
  let active=defaultRecipe.slice(),savedText=defaultRecipe.map(String),activeText=savedText.slice();
  for(const [name,indices] of rewardGroups){
    const box=document.createElement('fieldset'),legend=document.createElement('legend');
    legend.textContent=name;box.append(legend);
    const grid=document.createElement('div');grid.className='grid';
    for(const i of indices){
      const label=document.createElement('label'),input=document.createElement('input');
      input.type='number';input.step='any';input.required=true;input.min=min;input.max=max;
      input.id=`reward-${i}`;input.value=active[i];input.oninput=onInput;
      label.append(labels[i],input);grid.append(label);inputs[i]=input;
    }
    box.append(grid);byId('rewardFields').append(box);
  }
  bindRecipeSteppers(byId('rewardFields'));
  const fill=cfg=>inputs.forEach((input,i)=>{input.value=cfg[i]});
  const draft=()=>normalizeRecipe(inputs.map(input=>input.valueAsNumber));
  const apply=byId('applyRewards');
  apply.onclick=()=>onApply(draft(),inputs.map(input=>input.value));
  byId('rewardDefaults').onclick=()=>{fill(defaultRecipe);onInput()};
  byId('rewardSaved').onclick=()=>{fill(savedText);onInput()};
  byId('rewardUndo').onclick=()=>{fill(activeText);onInput()};
  return {
    sync(cfg,saved){
      active=normalizeRecipe(cfg);savedText=saved?.display??defaultRecipe.map(String);
      activeText=active.map((weight,i)=>Number(savedText[i])===weight?savedText[i]:String(weight));
      fill(activeText);
    },
    buttons(locked){
      const valid=inputs.every(input=>Number.isFinite(input.valueAsNumber)&&input.validity.valid);
      const changed=inputs.some((input,i)=>input.value!==activeText[i]);
      const needsDefault=inputs.some((input,i)=>input.value!==savedText[i]);
      apply.disabled=locked||!valid||!(changed||needsDefault);
      byId('rewardState').textContent=!valid?`请填写 ${min} 至 ${max} 的有限数值。`:
        changed?'有未应用的改动。':needsDefault?'当前配方与启动默认值不同。':'当前配方也是启动默认值。';
    },
    bill(bill){
      const node=byId('rewardBill');
      if(!bill){node.textContent='完成一局训练后显示本局各项计数与贡献。';return}
      const lines=bill.counts.flatMap((count,i)=>count?[`${labels[i]}：${count} × ${active[i]} = `+
        `${+(count*active[i]).toFixed(5)}`]:[]);
      node.textContent=`训练第 ${bill.seq} 局 · 未折扣总奖励 ${+bill.total.toFixed(5)}\n`+lines.join('\n');
    }
  };
}
