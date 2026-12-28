const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");
const heard=[], controls={}, clips={};
let time=0;
const page={addEventListener(){},getElementById(id){
  return controls[id]={classList:{toggle(){}},setAttribute(){}};
}};
class Audio {
  constructor(url){this.id=url.split("-")[1].split(".")[0];clips[this.id]=this;}
  play(){heard.push(this.id);return Promise.resolve();}
  pause(){heard.push("stop");}
}
vm.runInNewContext(fs.readFileSync(path.join(__dirname,"../web/voice.js"),"utf8"),
  {window:page,document:page,performance:{now:()=>time},Audio});
const s={run_id:"a",idx:1,driving:true,fatigue:{level:1},alerts:{system:[]}};
const tick=()=>page.dmsVoice.update(s);
tick();
assert.equal(heard.length,0);
s.fatigue.level=2;
s.alerts.system=[{key:"both_hands"}];
s.behavior={hands:2};
tick();tick();
assert.deepEqual(heard,["fatigue"]);
time=4000;s.idx++;tick();clips.fatigue.onended();
assert.deepEqual(heard,["fatigue","hands"]);
clips.hands.onended();time=8000;s.idx++;tick();
assert.equal(heard.length,2);
time=16000;s.idx++;tick();s.driving=false;tick();
assert.deepEqual(heard,["fatigue","hands","fatigue","stop"]);
s.run_id="b";s.driving=true;s.fatigue.level=0;tick();
assert.equal(heard.at(-1),"hands");
s.behavior.hands=1;tick();
assert.equal(heard.at(-1),"stop");
s.run_id="c";tick();
assert.equal(heard.at(-1),"stop");
s.behavior.hands=2;tick();
assert.equal(heard.at(-1),"hands");
controls["voice-toggle"].onclick();tick();
assert.equal(heard.at(-1),"stop");
console.log("PASS: priority, cooldown, parking, new driver and mute");
