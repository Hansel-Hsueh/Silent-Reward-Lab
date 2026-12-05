// Single source of truth for the workbench, worker and checkpoint decoder.
export const MODEL2='silent-v4/latent-ac.2';
export const fields={bins:['特征桶数',1024,8192],e:['特征嵌入维度',8,64],d:['对象 / 主干宽度',16,192],slots:['局面摘要数',1,8],depth:['主干深度（读入 + 读回轮数）',1,3],heads:['主干注意力头数',1,8],ff:['主干前馈宽度',16,384],h:['分支宽度',8,128],branchDepth:['分支深度',1,3],branchHeads:['分支注意力头数',1,8]};
export const standard=Object.freeze({bins:2048,e:32,d:96,slots:4,depth:1,heads:4,ff:160,h:64,branchDepth:1,branchHeads:2});
export const presets={standard,compare:{...standard,bins:4096},small:{...standard,e:16,d:48,ff:80,h:32,slots:2}};
export function layout2(shape=standard){if(!shape||Object.keys(shape).some(k=>!(Object.hasOwn(fields,k))))throw Error('未知模型配置');for(const [k,[label,min,max]] of Object.entries(fields))if(!Number.isInteger(shape[k])||shape[k]<min||shape[k]>max)throw Error(`${label}须为 ${min}–${max} 的整数`);
 const {bins,e,d,slots,depth,heads,ff,h,branchDepth,branchHeads}=shape;
 if(d%heads||h%branchHeads)throw Error('主干宽度和分支宽度必须分别能被对应 head 数整除');
 const L={d,h,e,shape:{...shape},size:0},take=n=>{const p=L.size;L.size+=n;return p};
 L.table=take(bins*e);L.obj=take(e*d);L.act=take(e*d);L.role=take(e*d);L.walk=take(d);L.fly=take(d);L.slots=take(slots*d);
 const projections=()=>({q:take(d*d),k:take(d*d),v:take(d*d),o:take(d*d)});
 L.blocks=Array.from({length:depth},()=>({read:projections(),write:projections(),up:take(ff*d),down:take(d*ff)}));
 L.value=take(d);L.bias=take(1);
 L.branches=Array.from({length:2},()=>({bind:take(d),layers:Array.from({length:branchDepth},(_,i)=>({q:take(h*(i?h:d)),kv:take(h*d)})),out:take(h)}));
 if(L.size>1500000)throw Error('配置超过 150 万参数上限');return L;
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
