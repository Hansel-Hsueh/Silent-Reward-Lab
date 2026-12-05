import {latent,maxParams,parameterLayout} from './checkpoint-schema.mjs';

export const {id:MODEL2,fields}=latent;
export const standard=Object.freeze({...latent.standard});
export const presets={standard,compare:{...standard,bins:4096},small:{...standard,e:16,d:48,ff:80,h:32,slots:2}};
export function layout2(shape=standard){
 const spec=Object.entries(fields);
 if(!shape||typeof shape!=='object'||Object.keys(shape).length!==spec.length)throw Error('未知模型配置');
 for(const [k,[label,min,max]] of spec){
   if(!Object.hasOwn(shape,k)||!Number.isInteger(shape[k])||shape[k]<min||shape[k]>max){
     throw Error(`${label}须为 ${min}–${max} 的整数`);
   }
 }
 const {e,d,heads,h,branchHeads}=shape;
 if(d%heads||h%branchHeads)throw Error('主干宽度和分支宽度必须分别能被对应 head 数整除');
 const layout=parameterLayout(latent.layout,shape);
 if(layout.size>maxParams)throw Error(`配置超过 ${maxParams.toLocaleString()} 参数上限`);
 return {d,h,e,shape:{...shape},...layout};
}

// Reference scenario, not a claim about every room. Maps are memoized separately.
export function estimateStep(shape,N=80,A=12){
 const {d,e,h,ff,slots,depth,branchDepth}=shape;
 const input=(2*N+A)*d*e;
 const trunk=depth*((4*N+4*slots)*d*d+4*N*slots*d+2*N*d*ff);
 const action=N*d*h*branchDepth+A*(d*h+(branchDepth-1)*h*h)+2*A*N*h*branchDepth;
 return input+trunk+action+A*h+d;
}
export function layoutNew(shape){
 const L=layout2(shape);
 if(estimateStep(L.shape)>20_000_000)throw Error('参考场景超过 2,000 万次乘加/步，请缩减宽度或深度');
 return L;
}
