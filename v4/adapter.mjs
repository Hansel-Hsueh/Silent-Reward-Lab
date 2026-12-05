import {fields,layoutNew,estimateStep,presets as shapePresets,standard} from './shape.mjs';
import {checkSamples,checkpointHeader,commit,fresh,load,save} from './train.mjs';
import {boundarySize,play} from './batch.mjs';
import {ValidationReplay} from './validation-replay.mjs';
import {applyRecipe,defaultRecipe,labels,max,min,normalizeRecipe,rewardGroups} from './rewards.mjs';
import {checkLatestEvery,checkVerifyCount,checkVerifyEvery,emptyProgress,logValidation,resetHistory} from './progress.mjs';

const fieldSpec=key=>({key,label:fields[key][0],min:fields[key][1],max:fields[key][2]});

export const model={
  id:'v4',
  label:'v4',
  apiBase:'/api/v4',
  defaultsHeader:'v4-defaults',
  checkpointHeaderName:'v4-checkpoint',
  runDirPrefix:'checkpoints/v4/rl/',
  exportPrefix:'silent-v4-',
  defaultShape:standard,
  presets:[
    {key:'standard',label:'标准 · 约 20.5 万',shape:shapePresets.standard},
    {key:'compare',label:'对齐 v3 · 约 27 万',shape:shapePresets.compare},
    {key:'small',label:'轻量 · 多摘要',shape:shapePresets.small}
  ],
  shapeGroups:[
    {id:'trunk',title:'共享主干',fields:['bins','e','d','slots','depth','heads','ff'].map(fieldSpec)},
    {id:'branches',title:'动作分支',fields:['h','branchDepth','branchHeads'].map(fieldSpec)}
  ],
  validateShape(shape){
    return layoutNew(shape);
  },
  previewShape(shape){
    const L=layoutNew(shape);
    const cost=(estimateStep(shape)/1e6).toFixed(2);
    return {
      params:L.size,
      text:`${L.size.toLocaleString()} 参数 · 主干每头 ${shape.d/shape.heads} 维 · `+
        `分支每头 ${shape.h/shape.branchHeads} 维 · 约 ${cost}M 乘加/步`
    };
  },
  describeShape(shape){
    if(!shape)return '早期 v4（单头共享摘要）';
    return `主干 ${shape.d}×${shape.depth} / ${shape.heads}头 · ${shape.slots}摘要 · FFN ${shape.ff} · `+
      `分支 ${shape.h}×${shape.branchDepth} / ${shape.branchHeads}头 · 特征 ${shape.bins}×${shape.e}`;
  },
  fresh,
  commit,
  save,
  load,
  checkpointHeader,
  checkSamples,
  boundarySize,
  play,
  ValidationReplay,
  rewards:{defaultRecipe,labels,min,max,normalizeRecipe,rewardGroups,applyRecipe},
  progress:{emptyProgress,checkLatestEvery,checkVerifyEvery,checkVerifyCount,logValidation,resetHistory}
};
