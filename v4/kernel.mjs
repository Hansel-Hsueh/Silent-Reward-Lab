// Indexed, reusable Float64 arenas. Each reverse record is eight integers, not a closure.
import {RingCache} from './cache.mjs';
import {sameRow} from './features.mjs';

const EMBED=1, LINEAR=2, MERGE=3, GATE=4, COPY_PARAM=5, ATTEND=6, SINGLE=7, LINEAR_BATCH=8;
const RECORD=8;
const EMPTY_GRAD=new Float64Array(0);
function grow(buffer,size){
  if(buffer.length>=size)return buffer;
  let n=Math.max(128,buffer.length*2);
  while(n<size)n*=2;
  const out=new buffer.constructor(n);out.set(buffer);return out;
}

export class Frame {
  constructor(){
    this.v=new Float64Array(0);this.grad=new Float64Array(0);
    this.refs=new Int32Array(0);this.tape=new Int32Array(0);this.scales=new Float64Array(0);
    this.rows=[];this.routes=new Map();this.logits=new Int32Array(0);this.pBuffer=new Float64Array(0);
  }
  reset(w,record){
    this.w=w;this.record=record;this.used=0;this.refsUsed=0;this.ops=0;
    this.rows.length=0;this.routes.clear();
  }
  release(){
    this.reset(null,false);
    this.grad=EMPTY_GRAD;this.probs=null;
  }
  bytes(){
    return this.v.byteLength+this.refs.byteLength+this.tape.byteLength+this.scales.byteLength+
      this.logits.byteLength+this.pBuffer.byteLength;
  }
  vector(n){
    const at=this.used;this.used+=n;this.v=grow(this.v,this.used);return at;
  }
  list(n){
    const at=this.refsUsed;this.refsUsed+=n;this.refs=grow(this.refs,this.refsUsed);return at;
  }
  add(op,y,n,a=0,b=0,c=0,d=0,e=0,scale=1){
    if(!this.record)return;
    const i=this.ops++*RECORD;
    const t=this.tape=grow(this.tape,i+RECORD);
    t[i]=op;t[i+1]=y;t[i+2]=n;t[i+3]=a;t[i+4]=b;t[i+5]=c;t[i+6]=d;t[i+7]=e;
    this.scales=grow(this.scales,this.ops);this.scales[this.ops-1]=scale;
  }
  copy(at,source,n){const y=this.vector(n);this.v.set(source.subarray(at,at+n),y);return y}
  embed(row,n,stored){
    const y=this.vector(n),v=this.v,w=this.w;
    if(stored)v.set(stored,y);
    else{
      v.fill(0,y,y+n);
      for(let k=0;k<row.length;k+=2){
        const p=row[k]*n,scale=row[k+1];
        for(let i=0;i<n;i++)v[y+i]+=w[p+i]*scale;
      }
    }
    if(this.record){const i=this.rows.push(row)-1;this.add(EMBED,y,n,i)}
    return y;
  }
  linear(x,p,k,n,stored){
    const y=this.vector(n),v=this.v,w=this.w;
    if(stored)v.set(stored,y);
    else for(let i=0;i<n;i++){
      const j=p+i*k;let sum=0;
      // Preserve the original ascending dot-product order.
      for(let t=0;t<k;t++)sum+=w[j+t]*v[x+t];
      v[y+i]=sum;
    }
    this.add(LINEAR,y,n,x,p,k);
    return y;
  }
  // Four independent ascending dot products share each weight load. The tape
  // stores one record for the batch; reverse visits tokens in scalar tape order.
  linearBatch(xs,count,p,k,n){
    const ys=this.list(count),dest=this.vector(count*n),v=this.v,w=this.w,refs=this.refs;
    for(let i=0;i<count;i++)refs[ys+i]=dest+i*n;
    let i=0;
    for(;i+3<count;i+=4){
      const a=refs[xs+i],b=refs[xs+i+1],c=refs[xs+i+2],d=refs[xs+i+3],out=dest+i*n;
      for(let j=0;j<n;j++){
        const weight=p+j*k;
        let s0=0,s1=0,s2=0,s3=0;
        for(let t=0;t<k;t++){
          const z=w[weight+t];
          s0+=z*v[a+t];s1+=z*v[b+t];s2+=z*v[c+t];s3+=z*v[d+t];
        }
        v[out+j]=s0;v[out+n+j]=s1;v[out+2*n+j]=s2;v[out+3*n+j]=s3;
      }
    }
    for(;i<count;i++){
      const x=refs[xs+i],out=dest+i*n;
      for(let j=0;j<n;j++){
        let sum=0;
        for(let t=0;t<k;t++)sum+=w[p+j*k+t]*v[x+t];
        v[out+j]=sum;
      }
    }
    this.add(LINEAR_BATCH,dest,n,xs,p,k,count);
    return ys;
  }
  merge(xs,count,n,scale=1,tanh=true,stored){
    const y=this.vector(n),v=this.v,refs=this.refs;
    if(stored)v.set(stored,y);
    else{
      v.fill(0,y,y+n);
      for(let j=0;j<count;j++){
        const x=refs[xs+j];for(let i=0;i<n;i++)v[y+i]+=v[x+i]*scale;
      }
      if(tanh)for(let i=0;i<n;i++)v[y+i]=Math.tanh(v[y+i]);
    }
    this.add(MERGE,y,n,xs,count,+tanh,0,0,scale);
    return y;
  }
  pair(a,b,n){const l=this.list(2);this.refs[l]=a;this.refs[l+1]=b;return this.merge(l,2,n)}
  one(x,n){const l=this.list(1);this.refs[l]=x;return this.merge(l,1,n)}
  gate(x,p,n,stored){
    const y=this.vector(n);
    if(stored)this.v.set(stored,y);
    else for(let i=0;i<n;i++)this.v[y+i]=this.v[x+i]*this.w[p+i];
    this.add(GATE,y,n,x,p);return y;
  }
  parameter(p,n){const y=this.copy(p,this.w,n);this.add(COPY_PARAM,y,n,p);return y}
  attention(q,keys,values,count,n,heads,legacy=false){
    const y=this.vector(n),ps=this.vector(count*heads),v=this.v,refs=this.refs;
    const dim=n/heads,scale=1/Math.sqrt(dim);
    v.fill(0,y,y+n);
    for(let head=0;head<heads;head++){
      const lo=head*dim,hi=lo+dim,base=ps+head*count;let max=-Infinity,sum=0;
      for(let t=0;t<count;t++){
        const k=refs[keys+t];let dot=0;
        for(let i=lo;i<hi;i++)dot+=v[q+i]*v[k+i];
        const score=dot*scale;v[base+t]=score;if(score>max)max=score;
      }
      for(let t=0;t<count;t++){v[base+t]=Math.exp(v[base+t]-max);sum+=v[base+t]}
      for(let t=0;t<count;t++)v[base+t]/=sum;
      for(let t=0;t<count;t++){
        const x=refs[values+t],prob=v[base+t];
        for(let i=lo;i<hi;i++)v[y+i]+=prob*v[x+i];
      }
    }
    this.add(legacy?SINGLE:ATTEND,y,n,q,keys,values,count,ps,heads);
    return y;
  }
  output(count,value,bias){
    this.pBuffer=grow(this.pBuffer,count);
    const p=this.pBuffer.subarray(0,count);let max=-Infinity;
    for(let i=0;i<count;i++){const score=this.v[this.logits[i]];p[i]=score;if(score>max)max=score}
    let sum=0;
    for(let i=0;i<count;i++){p[i]=Math.exp(p[i]-max);sum+=p[i]}
    for(let i=0;i<count;i++)p[i]/=sum;
    this.probs=p;this.valueAt=value;this.bias=bias;this.value=this.v[value]+this.w[bias];
  }
  reverse(target,i,adv,critic,dirty){
    if(!this.record)throw Error('inference frame');
    const g=this.grad=grow(this.grad,this.used),v=this.v,w=this.w,t=this.tape,refs=this.refs,p=this.probs;
    g.fill(0,0,this.used);
    for(let j=0;j<p.length;j++)g[this.logits[j]]=adv*(+(i===j)-p[j]);
    g[this.valueAt]=critic;target[this.bias]+=critic;
    for(let s=this.ops-1;s>=0;s--){
      const at=s*RECORD,op=t[at],y=t[at+1],n=t[at+2];
      const a=t[at+3],b=t[at+4],c=t[at+5],d=t[at+6],e=t[at+7],scale=this.scales[s];
      switch(op){
        case EMBED:{
          const row=this.rows[a];
          for(let k=0;k<row.length;k+=2){
            const id=row[k],offset=id*n,weight=row[k+1];
            if(dirty)dirty[id]=1;
            for(let j=0;j<n;j++)target[offset+j]+=g[y+j]*weight;
          }
          break;
        }
        case LINEAR:
          for(let j=0;j<n;j++){
            const z=g[y+j],base=b+j*c;
            for(let k=0;k<c;k++){g[a+k]+=z*w[base+k];target[base+k]+=z*v[a+k]}
          }
          break;
        case LINEAR_BATCH:
          for(let token=d-1;token>=0;token--){
            const x=refs[a+token],out=y+token*n;
            for(let j=0;j<n;j++){
              const z=g[out+j],base=b+j*c;
              for(let k=0;k<c;k++){g[x+k]+=z*w[base+k];target[base+k]+=z*v[x+k]}
            }
          }
          break;
        case MERGE:
          for(let j=0;j<b;j++){
            const x=refs[a+j];
            for(let k=0;k<n;k++)g[x+k]+=scale*g[y+k]*(c?1-v[y+k]**2:1);
          }
          break;
        case GATE:
          for(let j=0;j<n;j++){g[a+j]+=g[y+j]*w[b+j];target[b+j]+=g[y+j]*v[a+j]}
          break;
        case COPY_PARAM:
          for(let j=0;j<n;j++)target[a+j]+=g[y+j];
          break;
        case ATTEND:case SINGLE:{
          const dim=n/scale,norm=1/Math.sqrt(dim);
          for(let head=0;head<scale;head++){
            const lo=head*dim,hi=lo+dim,base=e+head*d;
            for(let j=0;j<d;j++){
              const key=refs[b+j],value=refs[c+j],prob=v[base+j];let dot=0;
              for(let k=lo;k<hi;k++)dot+=g[y+k]*(v[value+k]-v[y+k]);
              const ds=prob*norm*dot;
              if(op===SINGLE)for(let k=lo;k<hi;k++){
                g[key+k]+=prob*g[y+k]+ds*v[a+k];g[a+k]+=ds*v[key+k];
              }
              else for(let k=lo;k<hi;k++){
                g[a+k]+=ds*v[key+k];g[key+k]+=ds*v[a+k];g[value+k]+=prob*g[y+k];
              }
            }
          }
          break;
        }
      }
    }
  }
}

export class FrozenCache {
  constructor(){
    this.base=new RingCache(1024);this.role=new RingCache(512);this.action=new RingCache(512);
    this.routes=new RingCache(768);this.act=null;
  }
  enter(act){if(act!==this.act){this.routes.clear();this.act=act}}
}

export function code(frame,L,row,offset,bank){
  const stored=bank?.get(row),e=L.e??16;
  if(stored&&!frame.record)return frame.copy(e,stored,L.d);
  const embedded=frame.embed(row,e,stored?.subarray(0,e));
  const out=frame.linear(embedded,offset,e,L.d,stored?.subarray(e));
  if(bank&&!stored){
    const saved=new Float64Array(e+L.d);
    for(let i=0;i<e;i++)saved[i]=frame.v[embedded+i];
    for(let i=0;i<L.d;i++)saved[e+i]=frame.v[out+i];
    bank.set(row,saved);
  }
  return out;
}

function route(frame,L,node,cache){
  const prior=frame.routes.get(node);
  if(prior!==undefined)return prior;
  const saved=cache?.routes.get(node),d=L.d;
  if(saved&&!frame.record){
    const out=frame.copy(d*4,saved,d);frame.routes.set(node,out);return out;
  }
  const own=code(frame,L,node.row,L.obj,cache?.base),links=frame.list(3);
  frame.refs[links]=own;let count=1,parts;
  if(cache&&!saved)parts=new Float64Array(d*5);
  for(let kind=0;kind<2;kind++){
    const children=kind?node.fly:node.walk;
    if(!children.length)continue;
    const index=frame.list(children.length);
    for(let i=0;i<children.length;i++){
      const child=route(frame,L,children[i],cache);frame.refs[index+i]=child;
    }
    const p=kind*d*2;
    const mean=frame.merge(index,children.length,d,1/children.length,false,saved?.subarray(p,p+d));
    const gated=frame.gate(mean,kind?L.fly:L.walk,d,saved?.subarray(p+d,p+2*d));
    if(parts){parts.set(frame.v.subarray(mean,mean+d),p);parts.set(frame.v.subarray(gated,gated+d),p+d)}
    frame.refs[links+count++]=gated;
  }
  const out=frame.merge(links,count,d,1,true,saved?.subarray(d*4));
  if(parts){parts.set(frame.v.subarray(out,out+d),d*4);cache.routes.set(node,parts)}
  frame.routes.set(node,out);return out;
}

export function inputBank(frame,L,x,cache){
  const n=x.objects.length,mem=frame.list(n);
  for(let i=0;i<n;i++){
    const obj=x.objects[i];
    const base=obj.route?route(frame,L,obj.route,cache):code(frame,L,obj.base,L.obj,obj.dynamic?null:cache?.base);
    const role=code(frame,L,obj.role,L.role,cache?.role),out=frame.pair(base,role,L.d);
    frame.refs[mem+i]=out;
  }
  return mem;
}

export function queryInput(frame,L,action,objects,bind,cache){
  const d=L.d,parts=frame.list(3);let n=1;
  const own=code(frame,L,action.row,L.act,action.dynamic?null:cache?.action);frame.refs[parts]=own;
  if(action.refs.length){
    const links=frame.list(action.refs.length);
    for(let j=0;j<action.refs.length;j++)frame.refs[links+j]=frame.refs[objects+action.refs[j]];
    const content=frame.merge(links,action.refs.length,d,1/Math.sqrt(action.refs.length),false);
    frame.refs[parts+n++]=content;
  }
  if(action.target!=null){
    const target=frame.gate(frame.refs[objects+action.target],bind,d);
    frame.refs[parts+n++]=target;
  }
  return frame.merge(parts,n,d);
}

// Deduplicate inference only. A retained tape keeps separate adjoints and exact summation order.
export function duplicate(x,i){
  const a=x.actions[i];
  for(let j=0;j<i;j++){
    const b=x.actions[j];
    if(a.target!==b.target||a.refs.length!==b.refs.length||!sameRow(a.row,b.row))continue;
    let same=true;
    for(let k=0;k<a.refs.length&&same;k++){
      const lhs=x.objects[a.refs[k]],rhs=x.objects[b.refs[k]];
      same=lhs===rhs||lhs.route===rhs.route&&(lhs.base===rhs.base||
        lhs.base!=null&&rhs.base!=null&&sameRow(lhs.base,rhs.base))&&sameRow(lhs.role,rhs.role);
    }
    if(same)return j;
  }
  return -1;
}
export function logitsBuffer(frame,n){frame.logits=grow(frame.logits,n)}
export function result(frame,g){
  return {p:frame.probs,value:frame.value,backward(i,adv,critic){frame.reverse(g,i,adv,critic)}};
}
