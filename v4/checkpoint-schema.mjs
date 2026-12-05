import schema from './checkpoint-schema.json' with {type:'json'};

export const {legacy,latent,samples,progress,version,maxParams}=schema;
const resolve=(value,scope)=>typeof value==='number'?value:scope[value];

// JSON layout order is tensor order. Leaves multiply dimensions; repeat groups
// optionally bind the first/later branch input width. Python only needs the size.
export function parameterLayout(spec,dimensions){
  let size=0;
  function walk(node,dims){
    if(Array.isArray(node)){
      const offset=size;
      size+=node.reduce((n,factor)=>n*resolve(factor,dims),1);
      return offset;
    }
    if(Object.hasOwn(node,'repeat')){
      return Array.from({length:resolve(node.repeat,dims)},(_,i)=>walk(
        node.layout,node.input?{...dims,input:resolve(node.input[+(i>0)],dims)}:dims
      ));
    }
    return Object.fromEntries(Object.entries(node).map(([key,child])=>[key,walk(child,dims)]));
  }
  return {...walk(spec,dimensions),size};
}

export function checkedProgressRow(kind,row,seq){
  if(!row||typeof row!=='object'||Array.isArray(row))return null;
  const scope={seq,n:row.n,maxVerifyCount:progress.maxVerifyCount,
    traceBlock:progress.traceBlock,maxPending:progress.traceBlock-1};
  const copy={};
  for(const [key,[type,min,max]] of Object.entries(progress.rows[kind])){
    const value=row[key];
    if(!(type==='int'?Number.isSafeInteger(value):Number.isFinite(value))||
      !(value>=resolve(min,scope)&&value<=resolve(max,scope)))return null;
    copy[key]=value;
  }
  return copy;
}
