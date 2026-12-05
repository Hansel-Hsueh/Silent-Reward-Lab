// Both plots use completed training episodes on x, but never mix their y values.
const names={reward:'奖励',floor:'最终楼层',wins:'碎心局数'};
const fmt=n=>Number(n.toFixed(2)).toString();
export function drawCurve(svg,label,rows,metric,evaluation=false){
  svg.replaceChildren();const tail=rows.at(-1);
  label.textContent=tail?`最近 ${rows.length} ${evaluation?'次验证':'局训练'} · 第 ${tail.seq} 局${evaluation?'时验证':''}：${evaluation&&metric!=='wins'?'平均':''}${names[metric]} ${fmt(tail[metric])}${metric==='wins'?'/'+tail.n:''}`:
    evaluation?'暂无验证记录':'暂无训练记录';
  if(!tail)return;
  const node=(tag,attrs,value)=>{
    const el=document.createElementNS(svg.namespaceURI,tag);
    for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);
    if(value!==undefined)el.textContent=value;
    svg.append(el);return el;
  };
  const begin=rows[0].seq,span=tail.seq-begin,values=rows.map(p=>p[metric]);
  let lo=Math.min(...values),hi=Math.max(...values);
  const pad=(hi-lo)*.1||Math.max(.5,Math.abs(hi)*.02);lo-=pad;hi+=pad;
  const x=p=>span?62+516*(p.seq-begin)/span:320,y=v=>116-99*(v-lo)/(hi-lo);
  const text=(px,py,str,anchor)=>node('text',{x:px,y:py,'text-anchor':anchor,fill:'#c0d3c8','font-size':12},str);
  for(const [v,py] of [[hi,17],[(hi+lo)/2,66.5],[lo,116]]){
    node('line',{x1:62,x2:578,y1:py,y2:py,stroke:'#365246'});text(56,py+4,fmt(v),'end');
  }
  if(span){text(62,140,'第 '+begin+' 局','start');text(578,140,'第 '+tail.seq+' 局','end')}
  else text(320,140,'第 '+tail.seq+' 局','middle');
  const color=evaluation?'#efb981':'#9ae1ae';
  if(span)node('polyline',{points:rows.map(p=>x(p)+','+y(p[metric])).join(' '),fill:'none',stroke:color,'stroke-width':2});
  for(const p of rows){
    const dot=node('circle',{cx:x(p),cy:y(p[metric]),r:span?2.6:4,fill:color});
    const title=document.createElementNS(svg.namespaceURI,'title');
    title.textContent=`第 ${p.seq} 局 · ${evaluation?'固定验证均值':'训练'}：奖励 ${fmt(p.reward)}，楼层 ${fmt(p.floor)}${evaluation?'，碎心 '+p.wins+'/'+p.n:''}`;
    dot.append(title);
  }
}
