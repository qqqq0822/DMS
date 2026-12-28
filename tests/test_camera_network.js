/* Run with node tests/test_camera_network.js. Simulated clock, no camera access. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const elements = {};
let now = 0, timer, status = 503, quality;
const dom = {
  addEventListener() {},
  getElementById(id) { return elements[id] ??= {}; },
  createElement() {
    return {getContext:()=>({drawImage(){}}),toBlob(fn,type,q){quality=q;fn({});}};
  }
};
const context = vm.createContext({
  window:dom, document:dom, performance:{now:()=>now}, AbortSignal,
  setInterval(fn){timer=fn;},clearInterval(){timer=null;},
  fetch:async()=>({ok:status===200,status})
});
vm.runInContext(fs.readFileSync(path.join(__dirname,"../web/camera.js"),"utf8"),context);
const video = elements["cam-preview"];
video.readyState = 3;
const begin = () => vm.runInContext('cameraToken="test";pump(cameraToken)',context);
async function advance(ms){
  now+=ms;
  video.currentTime=now/1000;
  timer();
  await new Promise(resolve=>setImmediate(resolve));
}
(async()=>{
  begin();
  await advance(50);
  assert.equal(elements["replay-error"].hidden,false);
  assert.ok(timer);
  status=200;
  await advance(250);
  assert.equal(quality,.75);
  assert.equal(elements["replay-error"].hidden,true);
  await advance(100);
  assert.equal(quality,.9);
  status=409;
  await advance(100);
  assert.equal(timer,null);
  begin();
  status=503;
  await advance(100);
  await advance(8001);
  assert.equal(timer,null);
  console.log("PASS: transient failure, recovery, session expiry, outage cutoff");
  let socket, sent = 0;
  const queue = [];
  Object.assign(context,{Blob,URL,location:new URL("https://example.test/"),
    WebSocket:class {
      constructor(){socket=this;this.bufferedAmount=0;this.readyState=1;}
      send(data){
        if(typeof data==="string") return this.onmessage({data:"ready"});
        queue.push({at:now+550,n:String(++sent)});
      }
      close(){this.onclose();}
    }
  });
  status=200;
  vm.runInContext('cameraToken="remote";pump(cameraToken,true)',context);
  await advance(50);
  socket.onopen();
  for(let i=0;i<100;i++){
    while(queue.length && queue[0].at<=now) socket.onmessage({data:queue.shift().n});
    await advance(50);
  }
  assert.ok(sent>=70 && queue.length<=14);
  console.log("550ms simulated RTT:",sent/5,"sent FPS");
  socket.close();
  await advance(150);
  assert.ok(timer);
  const view = dom.getElementById("remote-view");
  view.getContext = () => ({
    save(){},restore(){},
    setTransform(...args){assert.deepEqual(args,[-1,0,0,1,view.width,0]);},
    drawImage(){view.drawn=true;}
  });
  dom.getElementById("live").removeAttribute = key => {assert.equal(key,"src");};
  context.VideoFrame = class {constructor(_,options){this.timestamp=options.timestamp;} close(){}};
  context.VideoEncoder = class {
    constructor({output}){this.output=output;}
    configure(config){assert.equal(config.codec,"vp8");}
    encode(frame){this.output({timestamp:frame.timestamp,byteLength:10,copyTo(){}});}
    close(){}
  };
  vm.runInContext('cameraToken="compressed";compactView(true);pump(cameraToken,true,true)',context);
  await advance(50);
  assert.equal(elements["local-view"].hidden,false);
  assert.equal(elements.live.hidden,true);
  socket.onopen();
  socket.send = bytes => {
    assert.equal(new DataView(bytes.buffer).getUint32(0),0x80000001);
  };
  await advance(50);
  socket.onmessage({data:JSON.stringify({ack:1,overlay:{seq:1,hands:[],objects:[]}})});
  assert.ok(view.drawn && !view.hidden);
  elements["view-mode"].onclick();
  assert.ok(view.hidden && !elements["local-view"].hidden);
  elements["view-mode"].onclick();
  socket.close();
  await advance(1700);
  assert.equal(elements.live.src,undefined);
  assert.ok(view.hidden && !elements["local-view"].hidden);
  vm.runInContext("stopCamera()",context);
  assert.ok(view.hidden && elements.live.src.startsWith("/video"));
  console.log("PASS: compressed frame header, overlay alignment, JPEG fallback");
  let attempts=0;
  dom.isSecureContext=true;
  elements["cam-dialog"].open=true;
  video.play=async()=>{};
  video.videoWidth=640;
  video.videoHeight=480;
  const track={stop(){}};
  context.navigator={mediaDevices:{
    async getUserMedia(opts){
      attempts++;
      if (opts.video!==true) throw {name:"OverconstrainedError"};
      return {getTracks:()=>[track],getVideoTracks:()=>[track]};
    },
    async enumerateDevices(){throw new Error("Enumeration unavailable");}
  }};
  await vm.runInContext("preview()",context);
  assert.equal(attempts,2);
  assert.ok(video.srcObject && !elements["cam-start"].disabled);
  track.onended();
  assert.ok(!elements["cam-retry"].hidden && elements["cam-start"].disabled);
  context.navigator.mediaDevices.getUserMedia=async()=>{throw {name:"NotAllowedError"};};
  await elements["cam-retry"].onclick();
  assert.match(elements["cam-status"].textContent,/NotAllowedError/);
  console.log("PASS: device fallback, optional enumeration, disconnect and permission errors");
})();
