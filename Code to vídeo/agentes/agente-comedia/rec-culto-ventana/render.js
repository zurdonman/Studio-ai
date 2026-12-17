'use strict';
const fs=require('fs'),path=require('path');
const dir=__dirname;
let helpers=fs.readFileSync(path.join(dir,'../rec-reconstruido/render.js'),'utf8').split('const SHOTS=')[0].replace("process.env.REC_OUT||'video/out/rec-reconstruido'","process.env.REC_OUT||'video/out/rec-culto-ventana'");
let previous=fs.readFileSync(path.join(dir,'../rec-directo-calle/runtime.js'),'utf8').split("if(process.argv.includes('--preview'))")[0];
previous=previous.replace('function route(t){return OUTSIDE?', 'function routeOld(t){return OUTSIDE?');
previous=previous.replaceAll('video/out/rec-directo-calle/mouth.json','video/out/rec-culto-ventana/mouth.json').replaceAll('video/out/rec-directo-calle/timeline.json','video/out/rec-culto-ventana/timeline.json');
previous=previous.replace(' // Two-bone legs:', ` if(G>=149){let save=T;T=[];for(let side of [-1,1]){let phase=t*10+side*Math.PI*.5,kick=r.walk?.10*Math.sin(phase):0;ellipsoid([side*.13,.56,kick],[.094,.27,.095],pantsMat);ellipsoid([side*.13,.25,kick*.5],[.087,.27,.087],pantsMat);box(side*.13,.045,kick*.5+.035,.17,.09,.27,black);}let legs=new Float32Array(T);T=save;R.meshPBR(transformTrisPBR(legs,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});return;}
 // Two-bone legs:`);
const extension=fs.readFileSync(path.join(dir,'continuation.js'),'utf8');
const driver=`
const legacyActing=acting,legacyArms=armValues,legacyFeet=feet;
const redEyes=mat('cult red eyes',[.65,.015,.008],0,[.9,.01,.005]);
function route(t){return G<149?routeOld(t):cultRoute(t);}
feet=function(t,side){if(G<149)return legacyFeet(t,side);let r=cultRoute(t),phase=t*10+side*Math.PI*.5;return [r.x+side*.13*Math.cos(r.yaw)+Math.sin(r.yaw)*.10*Math.sin(phase),r.y+.04+Math.max(0,Math.cos(phase))*.10,r.z-side*.13*Math.sin(r.yaw)+Math.cos(r.yaw)*.10*Math.sin(phase)];};
acting=function(t,R){if(G<149)return legacyActing(t,R);let r=route(t),desired=Math.atan2(R.eye[0]-r.x,R.eye[2]-r.z),push=t>=54&&t<72,body=r.walk?r.yaw:push?Math.PI:desired;return {bodyYaw:body,headYaw:push?0:Math.max(-1.1,Math.min(1.1,angleDiff(desired,body))),headPitch:0,dani:t>=91,listen:false};};
armValues=function(side,t,r){if(G<149)return legacyArms(side,t,r);let push=t>=54&&t<72;return {a:push?-1.1:r.walk?Math.sin(t*11+side*3)*.38:t>=91&&side===1?-.5:0,b:push?-.15:t>=91?-.4:0};};
function cultFrame(n,outputFrame){let t=n/FPS;G=149+t;OUTSIDE=false;let C=cultCamera(t),R=new RenderRealista(W,H);R.time=t;R.cam(C.eye,C.target,1.13);R.sunCol=[.02,.025,.02];R.skyCol=[.065,.075,.06];R.floorCol=[.02,.022,.02];R.fogMax=.12;R.fogNear=10;R.fogFar=28;R.fogCol=[.01,.017,.014];R.pointLights=[{x:C.eye[0],y:C.eye[1],z:C.eye[2],r:.8,g:.78,b:.64,radius:8},{x:0,y:7.3,z:36,r:.65,g:.13,b:.06,radius:7}];R.gradBg([7,13,11],[10,17,14],[9,14,12]);R.meshPBR(cultRoom(t),mats,{cullBack:false});if(t<32)congregation(t,R);companion(t,R);let cv=new Canvas(W,H);R.blitInto(cv);cv.savePNG(O+'/frames/f'+String(outputFrame).padStart(5,'0')+'.png');}
function output(n){if(n<3576)frame(n);else cultFrame(n-3576,n);}
if(process.argv.includes('--preview'))for(let t of [9,36,53,71.5,100,129,148,151,161,170.5,176,182,191,200,209,219,231,245,257,265])output(Math.round(t*FPS));else for(let n=+(process.argv[2]||0),e=+(process.argv[3]||6408);n<e;n++){output(n);if(n%480===0)console.log('frame',n);}
`;
new Function('require','__dirname','process',helpers+'\n'+previous+'\n'+extension.replace('t>=17?exit:black','t>=17?redEyes:black')+'\n'+driver)(require,dir,process);
