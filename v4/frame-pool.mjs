import {Frame} from './kernel.mjs';

// The live budget covers BOTH idle and retained frames. Scratch and the shared
// adjoint workspace are separate. Evict idle buffers before sacrificing samples.
export class FramePool {
  constructor(){this.idle=[];this.bytes=0}
  trim(limit,slots){
    while(this.idle.length&&(this.idle.length>slots||this.bytes>limit))this.take();
  }
  take(){
    const frame=this.idle.pop();
    if(!frame)return new Frame(true,true);
    this.bytes-=frame.bytes();return frame;
  }
  put(frame,limit,slots){
    frame.release();
    if(frame.bytes()>limit||slots<1)return;
    this.trim(limit-frame.bytes(),slots-1);
    this.idle.push(frame);this.bytes+=frame.bytes();
  }
}
