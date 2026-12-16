'use strict';
const fs=require('fs'),assert=require('assert'),{pose,doorAngle,tableX,tableZ,SHOTS}=require('./render');
let maxSpeed=0,minClearance=100;for(let n=0;n<1728;n++){let t=n/24,p=pose(t),s=SHOTS.find(s=>s.start<=t&&t<s.end);assert(p.eye.every(Number.isFinite));assert(p.eye[1]>.8&&p.eye[1]<2.1);let width=p.eye[2]<18?1.40:2.4;assert(Math.abs(p.eye[0])<width);minClearance=Math.min(minClearance,width-Math.abs(p.eye[0]));if(n>0&&Math.floor((t-1/24)/4)===Math.floor(t/4)){let prev=pose(t-1/24).eye;maxSpeed=Math.max(maxSpeed,Math.hypot(...p.eye.map((v,i)=>v-prev[i]))*24);}assert(s);}
assert(SHOTS[0].start===0&&SHOTS.at(-1).end===72);for(let i=1;i<SHOTS.length;i++)assert(SHOTS[i-1].end===SHOTS[i].start);
assert(Math.abs(doorAngle(23))<.001);assert(Math.abs(doorAngle(48))>1.4);assert(Math.abs(tableZ(32)-18.8)<.001);assert(tableX(48)<-1.4);
// Escape crosses door plane only after leaf open and table moved clear.
let crossing=48;assert(Math.abs(doorAngle(crossing))>1.4);assert(Math.abs(tableX(crossing))>.625+.35);
let out={frames:1728,shots:SHOTS.length,duration:72,min_camera_side_clearance:minClearance,max_camera_speed_inside_shot:maxSpeed,door_closed_before_lock:true,escape_route_clear_at_48:true,limitations:'Anchor/trajectory assertions only; not mesh collision, full audiovisual review, or motion capture.'};fs.writeFileSync('video/out/rec-reconstruido/blocking-qa.json',JSON.stringify(out,null,2));console.log(out);
