// Approximate the live JS payload, not a claim about a particular VM's heap layout.
// Rows and route DAG nodes are immutable and often shared by many steps. Charge
// them once, including child lists; newly created object/action lists are charged
// on each step. The first over-budget observation ends the retained prefix.
export class ObservationBudget {
  constructor(limit){this.left=limit;this.seen=new WeakSet()}
  row(row){
    if(!row||this.seen.has(row))return;
    this.seen.add(row);this.left-=64+8*row.length;
  }
  route(node){
    if(!node||this.seen.has(node)||this.left<0)return;
    this.seen.add(node);this.row(node.row);
    this.left-=192+8*(node.walk.length+node.fly.length);
    for(const child of node.walk)this.route(child);
    for(const child of node.fly)this.route(child);
  }
  keep(obs){
    this.left-=192+72*obs.objects.length+136*obs.actions.length;
    for(const obj of obs.objects){
      if(this.left<0)return false;
      this.row(obj.base);this.row(obj.role);this.route(obj.route);
    }
    for(const action of obs.actions){
      if(this.left<0)return false;
      this.row(action.row);this.left-=8*action.refs.length;
    }
    return this.left>=0;
  }
}
