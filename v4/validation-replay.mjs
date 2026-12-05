import {rollout} from './train.mjs';

const RECENT_LOGS=3;
const fields=['seed','floor','act','steps','total','win','stop'];

// No revalidation or training here: every selected seed belongs to one completed
// validation, with the same frozen weights and settings regardless of later updates.
export class ValidationReplay {
  constructor(state,rows,id){
    this.summary={id,seq:state.seq,ascension:state.settings.ascension,
      seeds:rows.map(row=>Object.fromEntries(fields.map(key=>[key,row[key]])))};
    this.model={...state.model,w:state.model.w.slice()};
    this.settings=structuredClone(state.settings);
    this.logs=new Map([[0,rows[0].log]]);
  }
  at(call,index,id=this.summary.id){
    const row=this.summary.seeds[index];
    if(id!==this.summary.id||!Number.isInteger(index)||!row)throw Error('请从最近一次固定验证选择种子');
    let log=this.logs.get(index);
    if(log===undefined){
      const played=rollout(call,this.model,this.settings,row.seed,{record:true});
      if(fields.some(key=>played[key]!==row[key]))throw Error('回看结果与原验证不一致');
      log=played.log;
    }
    this.logs.delete(index);this.logs.set(index,log);
    if(this.logs.size>RECENT_LOGS)this.logs.delete(this.logs.keys().next().value);
    return {index,log};
  }
}
