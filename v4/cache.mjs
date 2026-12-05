// Bounded round-robin memo. Hits do not mutate Map insertion order.
export class RingCache {
  constructor(limit){
    this.keys=new Array(limit);
    this.map=new Map();
    this.next=0;
  }
  get(key){return this.map.get(key)}
  set(key,value){
    if(!this.map.has(key)){
      this.map.delete(this.keys[this.next]);
      this.keys[this.next]=key;
      this.next=(this.next+1)%this.keys.length;
    }
    this.map.set(key,value);
    return value;
  }
  clear(){
    this.map.clear();
    this.keys.fill(undefined);
    this.next=0;
  }
}
