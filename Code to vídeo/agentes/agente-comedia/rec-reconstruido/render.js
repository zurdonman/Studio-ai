'use strict';
const fs=require('fs'),path=require('path');
const {Canvas,RenderRealista}=require('../../../motor-escenarios-ab/lib-realista');
const {loadGLBPBR,transformTrisPBR}=require('../../../motor-escenarios-ab/glb-pbr-loader');
const O=path.resolve(process.env.REC_OUT||'video/out/rec-reconstruido');fs.mkdirSync(O+'/frames',{recursive:true});
const FPS=24,D=72,W=+(process.env.REC_W||432),H=W*16/9;
const mats=[];function mat(name,col,texId=0,emissive=[0,0,0]){mats.push({name,col,roughness:.88,metallic:0,emissive,texId,wrap:0});return mats.length-1;}
const wall=mat('plaster',[.22,.25,.23],2),lower=mat('green paint',[.065,.105,.09],2),wood=mat('old oak',[.10,.055,.025],10),metal=mat('iron',[.055,.065,.065]),floor=mat('tiles',[.16,.18,.16],11),ceiling=mat('ceiling',[.12,.14,.13],2),paper=mat('paper',[.4,.38,.29]),black=mat('void',[.006,.009,.008]),glass=mat('dirty glass',[.025,.055,.05]),skin=mat('skin',[.38,.25,.18],6),cloth=mat('sleeve',[.045,.06,.07],4),lamp=mat('lamp',[.45,.5,.4],0,[.36,.46,.34]),exit=mat('exit',[.04,.28,.14],0,[.025,.35,.12]),rust=mat('rust',[.12,.06,.025]),stain=mat('damp',[.075,.09,.075],2);
const entity=loadGLBPBR(path.resolve('Code to vídeo/motor-escenarios-ab/episodio-05-tunel-b/assets/entity_stalker.glb'),{materials:mats});
for(let m of mats)if(m.name==='eyes_red'){m.col=[.12,.075,.025];m.emissive=[.16,.08,.018];}
// Reduce glowing marbles to recessed pinpoints, preserving the Sculta skull.
for(let [name,part] of Object.entries(entity.parts))if(name==='eyes'){let a=part.tris;for(let i=0;i<a.length;i+=19)for(let v=0;v<3;v++){let o=i+v*6,cx=a[o]<0?-.072:.072;a[o]=cx+(a[o]-cx)*.36;a[o+1]=2.11+(a[o+1]-2.11)*.36;a[o+2]=.337+(a[o+2]-.34)*.36;}}
let T=[];const add=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),lerp=(a,b,q)=>a+(b-a)*q,clamp=q=>Math.max(0,Math.min(1,q)),smooth=q=>(q=clamp(q))*q*(3-2*q),mix=(a,b,q)=>a.map((x,i)=>lerp(x,b[i],q));
function rotate(p,a){return [p[0]*Math.cos(a)+p[2]*Math.sin(a),p[1],-p[0]*Math.sin(a)+p[2]*Math.cos(a)];}
function tri(a,b,c,m){let u=sub(b,a),v=sub(c,a),n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]],l=Math.hypot(...n)||1;n=n.map(x=>x/l);T.push(...a,...n,...b,...n,...c,...n,m);}
function box(x,y,z,sx,sy,sz,m,ang=0,pivot=null){let pts=[];for(let X of [-1,1])for(let Y of [-1,1])for(let Z of [-1,1]){let p=[x+X*sx/2,y+Y*sy/2,z+Z*sz/2];if(pivot)p=add(pivot,rotate(sub(p,pivot),ang));pts.push(p);}for(let f of [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]){tri(pts[f[0]],pts[f[1]],pts[f[2]],m);tri(pts[f[0]],pts[f[2]],pts[f[3]],m);}}
function ellipsoid(c,r,m){let N=12,K=8;const v=(i,j)=>[c[0]+r[0]*Math.sin(Math.PI*j/K)*Math.cos(2*Math.PI*i/N),c[1]+r[1]*Math.cos(Math.PI*j/K),c[2]+r[2]*Math.sin(Math.PI*j/K)*Math.sin(2*Math.PI*i/N)];for(let j=0;j<K;j++)for(let i=0;i<N;i++){tri(v(i,j),v(i+1,j),v(i+1,j+1),m);tri(v(i,j),v(i+1,j+1),v(i,j+1),m);}}
const SHOTS=[
[0,4,'hall','entry'],[4,8,'hall','advance'],[8,12,'phone','ring'],[12,16,'hall','listen'],[16,20,'hall','reveal'],[20,24,'door','close'],[24,28,'latch','lock'],[28,32,'table','push'],[32,36,'door','knocks'],[36,40,'door','silence'],[40,44,'glass','reflection'],[44,48,'glass','turn'],[48,52,'hall','escape'],[52,56,'hall','run'],[56,60,'exit','arrival'],[60,64,'exit','locked'],[64,68,'reverse','voice'],[68,72,'final','attack']].map((s,i)=>({id:i+1,start:s[0],end:s[1],camera:s[2],action:s[3]}));
function pose(t){let e=[0,1.64,2],look=[0,1.55,18];if(t<8)e[2]=lerp(2,8,clamp((t-1)/7));else if(t<12)e=[-.35,1.52,8.3],look=[-1.3,1.08,9.7];else if(t<20)e=[.1,1.65,lerp(8,16,clamp((t-12)/8))],look=[0,1.55,21];else if(t<24)e=[.35,1.65,20],look=[0,1.35,18];else if(t<28)e=[.1,1.5,19.35],look=[.52,1.30,18.04];else if(t<32)e=[0,1.67,lerp(21.5,20,clamp((t-28)/4))],look=[0,1.05,18.5];else if(t<40)e=[.4,1.65,21],look=[0,1.35,18];else if(t<48)e=[-.2,1.65,21],look=t<44?[2.35,1.55,21.3]:mix([2.35,1.55,21.3],[0,1.5,18],smooth((t-44)/1.2));else if(t<60)e=[0,1.65,lerp(17,1.6,clamp((t-48)/8))],look=[0,1.5,0];else if(t<64)e=[.30,1.5,1.30],look=[.42,1.25,.1];else if(t<68)e=[.1,1.64,1.5],look=[0,1.6,17];else e=[.1,1.64,1.5],look=[0,1.75,4];
 let running=t>=48&&t<56,walking=t<8||t>=12&&t<20;let f=running?17:walking?11:2;e[0]+=(running?.027:walking?.012:.003)*Math.sin(t*f/2);e[1]+=(running?.028:walking?.014:.002)*Math.sin(t*f);return {eye:e,target:look};}
function doorAngle(t){if(t<20)return 1.52;if(t<22.3)return 1.52*(1-smooth((t-20)/2.3));if(t<44.8)return t>=32&&t<35.5?.008*Math.sin(t*43):0;if(t<46.1)return -1.52*smooth((t-44.8)/1.3);return -1.52;}
function tableZ(t){return t<28?20.5:t<32?lerp(20.5,18.8,smooth((t-28)/4)):t<45?18.8:lerp(18.8,20.5,smooth((t-45)/1.4));}
function tableX(t){return t<45?0:lerp(0,-1.45,smooth((t-45)/1.4));}
function scene(t){T=[];
 // Connected 18m corridor and utility room. All dimensions are metres.
 box(0,-.11,11.5,5,.22,23,floor);box(0,2.95,11.5,5,.18,23,ceiling);
 for(let x of [-1.50,1.50]){box(x,1.50,9,.2,3,18,wall);box(x-Math.sign(x)*.11,.60,9,.018,1.20,18,lower);box(x-Math.sign(x)*.13,.12,9,.03,.20,18,wood);box(x-Math.sign(x)*.13,1.20,9,.03,.055,18,wood);}
 for(let x of [-2.50,2.50])box(x,1.5,20.5,.2,3,5,wall);
 box(0,1.5,23.1,5,3,.2,wall);
 for(let x of [-1.65,1.65])box(x,1.5,18,1.7,3,.18,wall);box(0,2.70,18,1.6,.6,.18,wall);
 for(let z of [3.5,7,10.5,14,17,21]){box(0,2.80,z,.80,.06,.22,lamp);box(0,2.85,z,.95,.05,.3,metal);}
 for(let z of [4,8,12,16]){for(let x of [-1.38,1.38]){box(x,1.15,z,.045,2.28,.86,wood);box(x-Math.sign(x)*.03,1.15,z,.02,2.12,.69,lower);box(x-Math.sign(x)*.055,1.10,z+.24,.07,.035,.12,metal);} }
 // Pipes and fasteners, conduits, old notices, floor seams, damp patches.
 for(let x of [-1.27,-1.12]){box(x,2.68,9,.065,.065,18,rust);for(let z=1;z<18;z+=1.3)box(x,2.68,z,.09,.09,.07,metal);}
 for(let z=.75;z<23;z+=.65){box(0,.002,z,2.8,.005,.008,metal);for(let x=-1.05;x<1.4;x+=.7)box(x,.003,z+.325,.008,.004,.65,metal);}
 for(let i=0;i<22;i++){let z=1+(i*1.713)%16;box((i%2?1:-1)*1.386,.2+(i*.391)%2,z,.009,.08+(i%4)*.09,.12+(i%3)*.07,stain);}
 for(let i=0;i<4;i++)box(-1.382,1.52+(i%2)*.18,5.6+i*.20,.013,.27,.15,paper);
 // Telephone on a real wall shelf.
 box(-1.18,.88,9.7,.42,.09,.65,wood);box(-1.13,.98,9.7,.27,.12,.22,black);box(-1.13,1.08,9.7,.30,.06,.065,metal,Math.sin(t*43)*(t>8&&t<12?.05:0),[-1.13,1.08,9.7]);
 // Exit: no handle inside. Push plate and a locked bar.
 for(let x of [-1.02,1.02])box(x,1.15,.05,.16,2.3,.18,wood);box(0,2.35,.05,2.2,.18,.18,wood);box(0,1.1,.03,1.9,2.2,.1,lower);box(0,1.05,.12,1.6,.09,.08,metal);box(.7,1.05,.18,.10,.18,.08,rust);box(0,2.60,.15,.72,.20,.08,exit);
 // Door hinge on negative x; knob follows the leaf exactly.
 let a=doorAngle(t),pv=[-.73,0,18];box(0,1.15,18,1.44,2.30,.09,wood,a,pv);box(.49,1.10,18.07,.25,.045,.07,metal,a,pv);
 for(let x of [-.8,.8])box(x,1.2,18,.12,2.4,.2,wood);
 let bolt=lerp(.2,0,smooth((t-24.6)/1.0));box(.68+bolt,1.44,18.10,.32,.065,.07,metal);
 // Movable table with four rigid legs; lateral kick leaves exit route free.
 let tz=tableZ(t),tx=tableX(t);box(tx,.92,tz,1.25,.10,.70,wood);for(let x of [-.49,.49])for(let z of [-.23,.23])box(tx+x,.44,tz+z,.08,.88,.08,wood);
 // Storage shelf, cans, panel, wall glazing with frame.
 for(let y of [.4,1.1,1.8]){box(-2.12,y,21.9,.52,.07,1.6,metal);for(let z of [21.4,22,22.45])box(-2.12,y+.2,z,.23,.34,.22,wood);}
 for(let z of [21.1,22.7])box(-2.35,1.12,z,.06,2.25,.06,metal);
 box(2.38,1.55,21.25,.08,1.50,1.45,wood);box(2.325,1.55,21.25,.012,1.33,1.27,glass);
 for(let z of [20.65,21.85])box(2.30,1.55,z,.025,1.36,.025,metal);
 box(2.30,1.55,21.25,.025,.025,1.23,metal);
 // Hands are shown only at actual prop contacts, not floating HUD objects.
 if(t>=24.4&&t<26.2){let h=[.65+bolt,1.43,18.15];ellipsoid(h,[.075,.045,.06],skin);box(.7,1.25,18.45,.11,.35,.12,cloth);for(let i=0;i<4;i++)ellipsoid([h[0]-.07+i*.035,h[1]+.025,h[2]-.025],[.014,.024,.035],skin);}
 if(t>=28&&t<32){for(let side of [-1,1]){let h=[tx+side*.38,.96,tz+.38];ellipsoid(h,[.065,.035,.07],skin);box(h[0],.85,h[2]+.24,.10,.12,.38,cloth);}}
 return new Float32Array(T);}
function monster(t,R){let show=false,root=[0,0,21.4],yaw=0,reflect=false;
 if(t>=17.4&&t<18.3)show=true,root=[.15,0,21.7];
 if(t>=41.5&&t<43.2)show=true,reflect=true,root=[2.30,.05,21.2];
 if(t>=45.6&&t<46.5)show=true,root=[0,0,18.4];
 if(t>=65.2&&t<66.4)show=true,root=[0,0,13];
 if(t>=68.4&&t<70.0)show=true,root=[0,0,lerp(7,2.55,smooth((t-68.4)/1.4))];
 if(!show)return;
 yaw=Math.atan2(R.eye[0]-root[0],R.eye[2]-root[2]);
 for(let [name,part] of Object.entries(entity.parts)){
  let local=part.tris;
  if(t>=68.4&&name==='legs'){local=part.tris.slice();const zAt=u=>lerp(7,2.55,smooth((u-68.4)/1.4));for(let i=0;i<local.length;i+=19)for(let v=0;v<3;v++){let o=i+v*6,side=local[o]<0?0:.17,cycle=.34,k=Math.floor((t-68.4+side)/cycle),u=(t-68.4+side)/cycle-k,ct=68.4+k*cycle-side,A=zAt(ct),B=zAt(ct+cycle),fz=u<.55?A:lerp(A,B,smooth((u-.55)/.45)),lift=u<.55?0:.18*Math.sin((u-.55)/.45*Math.PI),w=clamp(1-local[o+1]/.90);local[o+2]+=(root[2]-fz)*w;local[o+1]+=lift*w;}}
  let q=transformTrisPBR(local,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]});
  // Glazing apparition is a compressed world-space reflection, not an overlay.
  if(reflect)q=transformTrisPBR(part.tris,{ry:-Math.PI/2,sx:.7,sy:.9,sz:.7,tx:root[0],ty:root[1],tz:root[2]});
  if(name.startsWith('arm')&&t>=68.4)q=transformTrisPBR(part.tris,{rx:-.6,py:1.7,ry:yaw,tx:root[0],ty:root[1],tz:root[2]});
  R.meshPBR(q,mats,{cullBack:false});
 }
}
function frame(n){let t=n/FPS,R=new RenderRealista(W,H),C=pose(t);R.time=t;R.cam(C.eye,C.target,1.08);R.sunCol=[.015,.021,.019];R.skyCol=[.045,.06,.055];R.floorCol=[.025,.022,.018];R.fogMax=.16;R.fogNear=8;R.fogFar=24;R.fogCol=[.007,.013,.011];
 let flick=t>17&&t<18.5||t>45&&t<46.5;let level=flick?.48+.32*Math.sin(t*37):1;
 let lights=[3.5,7,10.5,14,17,21].map(z=>({x:0,y:2.7,z,r:.32*level,g:.42*level,b:.32*level,radius:4.5})).sort((a,b)=>Math.abs(a.z-C.eye[2])-Math.abs(b.z-C.eye[2])).slice(0,2);lights.push({x:C.eye[0],y:C.eye[1]+.08,z:C.eye[2],r:.80,g:.80,b:.66,radius:6.5});R.pointLights=lights;
 R.gradBg([6,12,11],[8,15,13],[9,15,12]);if(t<70){R.meshPBR(scene(t),mats,{cullBack:false});monster(t,R);}let cv=new Canvas(W,H);R.blitInto(cv);cv.savePNG(O+'/frames/f'+String(n).padStart(5,'0')+'.png');}
if(require.main===module){fs.writeFileSync(path.join(__dirname,'shots.json'),JSON.stringify(SHOTS,null,2));if(process.argv.includes('--preview'))for(let s of SHOTS)for(let t of [s.start+.2,(s.start+s.end)/2,s.end-.2])frame(Math.round(t*FPS));else for(let n=+(process.argv[2]||0),end=+(process.argv[3]||D*FPS);n<end;n++){frame(n);if(n%240===0)console.log('frame',n);}}
module.exports={pose,doorAngle,tableX,tableZ,SHOTS};
