// Indexed, reusable Float64 arenas. Each reverse record is eight integers, not a closure.
import {RingCache} from './cache.mjs';
import {sameRow} from './features.mjs';
import {useSIMD,forwardSIMD,withGradientArena} from './linear-simd.mjs';

const EMBED=1, LINEAR=2, MERGE=3, GATE=4, COPY_PARAM=5, ATTEND=6, SINGLE=7, LINEAR_BATCH=8, PAIR_BATCH=9;
const TANH=1, DISJOINT=2;
const RECORD=8;
const EMPTY_GRAD=new Float64Array(0);
function grow(buffer,size,pooled=false){
  if(buffer.length>=size)return buffer;
  // Pooled activation vectors dominate the retention budget. Above 64 KiB,
  // round a 1.25x growth to pages instead of keeping nearly 2x slack. Small
  // buffers and the one reusable scratch frame still grow geometrically by 2.
  let n=Math.max(128,buffer.length*2);
  if(pooled&&size>=8192)n=Math.ceil(Math.max(size,buffer.length*1.25)/1024)*1024;
  else while(n<size)n*=2;
  const out=new buffer.constructor(n);out.set(buffer);return out;
}

function linearForward(v,w,refs,xs,count,p,k,n,dest){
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
      const weight=p+j*k;let sum=0;
      for(let t=0;t<k;t++)sum+=w[weight+t]*v[x+t];
      v[out+j]=sum;
    }
  }
}

function linearReverse(g,v,w,refs,target,xs,count,p,k,n,y,disjoint){
  let i=count-1;
  if(disjoint)for(;i>=3;i-=4){
    const a=refs[xs+i],b=refs[xs+i-1],c=refs[xs+i-2],d=refs[xs+i-3],out=y+i*n;
    for(let j=0;j<n;j++){
      const base=p+j*k,z0=g[out+j],z1=g[out-n+j],z2=g[out-2*n+j],z3=g[out-3*n+j];
      for(let t=0;t<k;t++){
        const at=base+t,weight=w[at];
        g[a+t]+=z0*weight;g[b+t]+=z1*weight;g[c+t]+=z2*weight;g[d+t]+=z3*weight;
        target[at]=(((target[at]+z0*v[a+t])+z1*v[b+t])+z2*v[c+t])+z3*v[d+t];
      }
    }
  }
  for(;i>=0;i--){
    const x=refs[xs+i],out=y+i*n;
    for(let j=0;j<n;j++){
      const z=g[out+j],base=p+j*k;
      for(let t=0;t<k;t++){g[x+t]+=z*w[base+t];target[base+t]+=z*v[x+t]}
    }
  }
}

export class Frame {
  constructor(simd=true,pooled=false){
    this.simd=simd;this.pooled=pooled;this.forwardArena=null;
    this.v=new Float64Array(0);this.grad=new Float64Array(0);
    this.refs=new Int32Array(0);this.tape=new Int32Array(0);this.scales=new Float64Array(0);
    this.rows=[];this.routes=new Map();this.logits=new Int32Array(0);this.pBuffer=new Float64Array(0);
  }
  reset(w,record){
    this.w=w;this.record=record;this.used=0;this.refsUsed=0;this.ops=0;
    this.rows.length=0;this.routes.clear();this.forcedRow=null;
  }
  release(){
    this.reset(null,false);
    this.grad=EMPTY_GRAD;this.probs=null;this.forwardArena=null;
  }
  bytes(){
    return this.v.byteLength+this.refs.byteLength+this.tape.byteLength+this.scales.byteLength+
      this.logits.byteLength+this.pBuffer.byteLength;
  }
  vector(n){
    const at=this.used;this.used+=n;this.v=grow(this.v,this.used,this.pooled);return at;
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
  // Reverse chunks are safe only on disjoint inputs. In the latent model
  // recorded inputs are distinct, ascending vectors. Aliases use scalar reverse.
  linearBatch(xs,count,p,k,n,tanh=false){
    const ys=this.list(count),dest=this.vector(count*n),v=this.v,w=this.w,refs=this.refs;
    let disjoint=true,end=0;
    for(let i=0;i<count;i++){
      refs[ys+i]=dest+i*n;
      if(this.record){
        const x=refs[xs+i];
        if(x<end)disjoint=false;
        end=x+k;
      }
    }
    const simd=this.simd&&w instanceof Float32Array&&useSIMD(count,k,n,!!this.forwardArena);
    if(simd)forwardSIMD(v,w,refs,xs,count,p,k,n,dest,this.forwardArena);
    else linearForward(v,w,refs,xs,count,p,k,n,dest);
    if(tanh)for(let i=dest;i<dest+count*n;i++)v[i]=Math.tanh(0+v[i]);
    this.add(LINEAR_BATCH,dest,n,xs,p,k,count,(tanh?TANH:0)|(disjoint?DISJOINT:0));
    return ys;
  }
  pairBatch(as,bs,count,n){
    const ys=this.list(count),dest=this.vector(count*n),v=this.v,refs=this.refs;
    for(let i=0;i<count;i++){
      const a=refs[as+i],b=refs[bs+i],y=refs[ys+i]=dest+i*n;
      for(let k=0;k<n;k++)v[y+k]=Math.tanh((0+v[a+k])+v[b+k]);
    }
    this.add(PAIR_BATCH,dest,n,as,bs,count);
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
  forcedOutput(value,bias,actionRow){
    // softmax([logit]) = [1]; the policy logit has zero adjoint. Reuse
    // the value slot (reverse seeds its critic adjoint last). Keep the row
    // for the sparse reducer's "visited buckets" contract.
    this.forcedRow=actionRow;
    logitsBuffer(this,1);this.logits[0]=value;
    this.output(1,value,bias);
    return this;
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
  reverse(target,i,adv,critic,dirty,arena){
    if(!this.record)throw Error('inference frame');
    if(arena===undefined&&this.simd){
      // Standalone callers can inspect frame.grad; never expose a WASM view
      // that the next frame (or memory.grow) would invalidate.
      return withGradientArena(true,this.w,target,ctx=>{
        this.reverse(target,i,adv,critic,dirty,ctx);
        if(ctx){this.grad=grow(this.grad,this.used);this.grad.set(ctx.g)}
      });
    }
    arena?.prepare(this);
    const g=arena?.g??(this.grad=grow(this.grad,this.used)),v=arena?.v??this.v,w=arena?.w??this.w;
    const refs=arena?.refs??this.refs,t=this.tape,p=this.probs;
    if(arena)target=arena.dw;
    g.fill(0,0,this.used);
    if(dirty&&this.forcedRow)for(let k=0;k<this.forcedRow.length;k+=2)dirty[this.forcedRow[k]]=1;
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
          if(arena){arena.one(a,b,c,n,y);break}
          for(let j=0;j<n;j++){
            const z=g[y+j],base=b+j*c;
            for(let k=0;k<c;k++){g[a+k]+=z*w[base+k];target[base+k]+=z*v[a+k]}
          }
          break;
        case LINEAR_BATCH:
          if(e&TANH)for(let k=y;k<y+d*n;k++){
            const out=v[k];g[k]=0+g[k]*(1-out*out);
          }
          if(arena)arena.batch(a,b,c,n,y,d,e&DISJOINT);
          else linearReverse(g,v,w,refs,target,a,d,b,c,n,y,e&DISJOINT);
          break;
        case PAIR_BATCH:
          for(let i=c-1;i>=0;i--){
            const x0=refs[a+i],x1=refs[b+i],out=y+i*n;
            for(let k=0;k<n;k++){
              const h=v[out+k],z=g[out+k]*(1-h*h);
              g[x0+k]+=z;g[x1+k]+=z;
            }
          }
          break;
        case MERGE:
          if(b===1||b===2){
            const x0=refs[a],x1=refs[a+1];
            for(let k=0;k<n;k++){
              const h=v[y+k],z=(scale*g[y+k])*(c?1-h*h:1);
              g[x0+k]+=z;if(b===2)g[x1+k]+=z;
            }
          }else{
            // The output adjoints are not used again. Compute the derivative
            // once, while preserving the scale * g * derivative grouping.
            for(let k=0;k<n;k++){
              const h=v[y+k];g[y+k]=(scale*g[y+k])*(c?1-h*h:1);
            }
            for(let j=0;j<b;j++){
              const x=refs[a+j];for(let k=0;k<n;k++)g[x+k]+=g[y+k];
            }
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
          if(arena){arena.attention(y,a,b,c,d,n,scale,e,norm,op===SINGLE);break}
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
    // Route DAG nodes are keyed by identity and never reused for another act.
    // Keeping the bounded ring across acts also serves stored observations.
    this.routes=new RingCache(768);
  }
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
