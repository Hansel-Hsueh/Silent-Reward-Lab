import {row} from './features.mjs';

const key=node=>`${node.x},${node.y}`;
// Topology is per act. The separate frozen-weight cache in kernel.mjs holds learned activations.
function graph(obs){
  const nodes=new Map(),layers=new Map();
  for(const node of obs.map??[]){
    nodes.set(key(node),node);
    if(!layers.has(node.y))layers.set(node.y,[]);
    layers.get(node.y).push(node);
  }
  return {nodes,layers,memo:new Map(),front:new Map()};
}
export function frontier(obs,relics,ctx,boots=relics.find(relic=>relic.id==='WingedGreaves')){
  const location=obs.pos,y=location?.[1]??-1;
  const left=Math.min(3,Math.max(0,boots?.counter??0));
  if(ctx.mapAct!==obs.act||!ctx.graph){ctx.graph=graph(obs);ctx.mapAct=obs.act}
  const {nodes,layers,memo,front}=ctx.graph;
  const id=location?`${location[0]},${y}`:'start',here=nodes.get(id),cacheKey=`${id}:${left}`;
  const legalNext=obs.screen.type==='map'?obs.screen.next:null;
  if(!legalNext&&front.has(cacheKey))return front.get(cacheKey);
  function destinations(node,budget){
    const walk=(node.edges??[]).map(([x,nextY])=>nodes.get(`${x},${nextY}`)??{x,y:nextY,room:'Boss'})
      .filter(child=>child.y>node.y);
    const ordinary=new Set(walk.map(key));
    const fly=budget>0?(layers.get(node.y+1)??[]).filter(child=>!ordinary.has(key(child))):[];
    return {walk,fly};
  }
  function route(node,budget){
    const routeKey=key(node)+':'+budget;
    if(memo.has(routeKey))return memo.get(routeKey);
    const {walk,fly}=destinations(node,budget);
    const features=['room:'+(node.room??'Unknown'),node.emerald&&'burning elite',['map row',node.y,8],
      ['walk options',walk.length],['fly options',fly.length],['flights left',budget]];
    const result={row:ctx.features?ctx.features.row(...features):row(...features),
      walk:walk.map(child=>route(child,budget)),fly:fly.map(child=>route(child,budget-1))};
    memo.set(routeKey,result);return result;
  }
  const {walk,fly}=here?destinations(here,left):{walk:y===-1?(layers.get(0)??[]):[],fly:[]};
  // The simulator enumerates the actual frontier choices; later branches use only public edges.
  const choices=legalNext??[...walk,...fly],ordinary=new Set(walk.map(key));
  const result=choices.map(node=>{
    const flight=here&&!ordinary.has(key(node))&&left>0?1:0;
    return {x:node.x,flight,route:route(nodes.get(key(node))??node,Math.max(0,left-flight))};
  });
  if(!legalNext)front.set(cacheKey,result);
  return result;
}
