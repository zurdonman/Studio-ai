// Additional scene and performance controls for this version only.
let G=0,OUTSIDE=false;
const timeline=fs.existsSync('video/out/rec-directo-calle/timeline.json')?JSON.parse(fs.readFileSync('video/out/rec-directo-calle/timeline.json')):{clips:[]};
const INTRO=36,TOTAL=150;
function storyTime(g){let v=g-INTRO;return v<6?v*2:v+6;}
function movieTime(v){return INTRO+(v<12?v/2:v-6);}
function speechAt(g){return timeline.clips.find(c=>c.t<=g&&g<c.end)||null;}
function angleDiff(a,b){return Math.atan2(Math.sin(a-b),Math.cos(a-b));}
function streetRoute(t){let q=smooth((t-32)/4),z=lerp(-1.5,2,q);return {x:.38,z,y:0,yaw:t<32?Math.PI:Math.PI*(1-smooth((t-32)/.9)),walk:t>=32,speed:t<32?0:.875};}
function route(t){return OUTSIDE?streetRoute(t):routeInside(t);}
function facingCamera(t,R){let r=route(t);return Math.atan2(R.eye[0]-r.x,R.eye[2]-r.z);}
function acting(t,R){let r=route(t),s=speechAt(G),dani=s&&s.speaker==='Dani',listen=s&&s.speaker==='Adrián',desired=facingCamera(t,R),bodyYaw=r.yaw;
 if(!r.walk){
  if(OUTSIDE)bodyYaw=desired+.07*Math.sin(G*.8);
  else if(t>=64&&t<68.8)bodyYaw=Math.PI;
  else if(t>=116)bodyYaw=0;
  else if(t>=68.8&&t<80){let q=smooth((t-68.8)/.8);bodyYaw=Math.PI+angleDiff(desired,Math.PI)*q;}
  else bodyYaw=desired;
 }
 let rel=angleDiff(desired,bodyYaw),attention=(dani||listen||OUTSIDE)?1:.35;
 // During delivery the camera is placed in front, so this never needs an impossible neck rotation.
 let headYaw=Math.max(-1.15,Math.min(1.15,rel))*attention;
 if(!dani&&!listen&&!OUTSIDE&&t>40.6&&t<42.5)headYaw=-.65;
 let horizontal=Math.hypot(R.eye[0]-r.x,R.eye[2]-r.z),pitch=-Math.atan2(R.eye[1]-r.y-1.53,horizontal);
 let headPitch=Math.max(-.55,Math.min(.25,pitch))*attention+(dani?.025*Math.sin(G*7.5):listen?.035*Math.sin(G*3.4):.008*Math.sin(G*1.5));
 if(OUTSIDE&&G>=13.4&&G<20)headPitch+=.025*Math.sin(G*4.8);
 return {bodyYaw,headYaw,headPitch,dani:!!dani,listen:!!listen};
}
function armValues(side,t,r){let s=speechAt(G),talk=s&&s.speaker==='Dani',a=r.walk?Math.sin(t*2*Math.PI/.62+side*Math.PI/2)*.26:0,b=0;
 let contact=!OUTSIDE&&((t>=65&&t<68.8&&side===1)||(t>=115&&t<117.6&&side===1));
 if(contact)return {a:t>=115?-.95*(1-smooth((t-117)/.6)):-1.15,b:0};
 if(talk){a=side===1?(OUTSIDE?-.72-.16*Math.sin(G*4.6):r.walk?-.22-.12*Math.sin(G*4.6):-.42-.15*Math.sin(G*4.6)):-.13-.07*Math.sin(G*3.9);b=side===1?(OUTSIDE?-.8-.16*Math.sin(G*5.2):r.walk?-.35:-.65):-.22;}
 if(OUTSIDE&&G<3&&side===1){a=-.70;b=-.90;}
 if(OUTSIDE&&G>=24&&G<27&&side===1){a=-.78;b=-.25;}
 if(!OUTSIDE&&t>68.8&&t<80&&side===1&&!talk){a=-.22;b=-.3;}
 return {a,b};
}
function rxPoint(p,a,pivot){let d=sub(p,pivot),c=Math.cos(a),s=Math.sin(a);return add(pivot,[d[0],d[1]*c-d[2]*s,d[1]*s+d[2]*c]);}
function armPoint(side,t,r){let v=armValues(side,t,r),p=[side*.223,.84,0];p=rxPoint(p,v.b,[side*.223,1.08,0]);return rxPoint(p,v.a,[side*.223,1.35,0]);}
function shapeArm(src,side,t,r){let v=armValues(side,t,r),out=src.slice();for(let i=0;i<out.length;i+=19)for(let j=0;j<3;j++){let o=i+j*6,p=[out[o],out[o+1],out[o+2]];if(p[1]<1.08){p=rxPoint(p,v.b,[side*.223,1.08,0]);let ny=out[o+4],nz=out[o+5];out[o+4]=ny*Math.cos(v.b)-nz*Math.sin(v.b);out[o+5]=ny*Math.sin(v.b)+nz*Math.cos(v.b);}out[o]=p[0];out[o+1]=p[1];out[o+2]=p[2];}return transformTrisPBR(out,{rx:v.a,py:1.35});}
function faceDetails(t,R,root,yaw,perf){let save=T;T=[];let raised=perf.dani?.009*Math.sin(G*5):perf.listen?.013:0;for(let side of [-1,1]){box(side*.057,1.642+raised,.153,.049,.011,.012,black);let phase=(G+side*.013)%3.9;if(phase<.14){let q=Math.sin(phase/.14*Math.PI);ellipsoid([side*.057,1.598,.157],[.029,.033*q,.012],skin);}}let a=new Float32Array(T);T=save;a=transformTrisPBR(a,{ry:perf.headYaw,rx:perf.headPitch,py:1.53});R.meshPBR(transformTrisPBR(a,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});}
function camera(t){let r=routeInside(t),C=cameraInside(t),s=speechAt(G),dani=s&&s.speaker==='Dani';
 if(dani&&t<114){let dir=r.yaw===0?1:-1,z=Math.max(1.2,Math.min(30,r.z+dir*1.6));C={eye:[-.90,height(z)+1.62,z],target:[r.x,r.y+1.34,r.z]};}
 if(t>=68.8&&t<80)C={eye:[-.85,1.64,2.7],target:[r.x,1.34,.65]};
 // Listen to the camera rather than walking away during Adrian's questions.
 if(s&&s.speaker==='Adrián'&&t<12){let z=Math.min(11.1,r.z+1.9);C={eye:[-.8,1.66,z],target:[r.x,1.34,r.z]};}
 if(t>=116)C={eye:[-1.12,7.18,28.72],target:[.43,6.80,30.02]};
 C.eye[0]+=.003*Math.sin(G*5.2);return C;
}
function entryLeaves(){let a=1.48*(1-smooth((G-36.1)/1.1));for(let side of [-1,1]){let pivot=[side*1.76,0,.05],ang=side*a;box(side*.88,1.2,.05,1.75,2.4,.14,wood,ang,pivot);box(side*.16,1.1,.16,.24,.045,.075,metal,ang,pivot);} }
const stuccoWarm=mat('street facade',[.24,.20,.15],2),stuccoCool=mat('neighbour stone',[.14,.19,.20],2),pavement=mat('street paving',[.16,.18,.18],11),windowMat=mat('unlit panes',[.012,.027,.035]),warmLamp=mat('warm lantern',[.45,.35,.18],0,[.8,.48,.15]);
function streetWorld(t){world(0); // Connected interior remains visible through the actual entrance.
 box(0,-.12,-4.5,24,.24,9,pavement);box(0,-.25,-10,28,.25,4,floor);
 for(let z=-8.7;z<0;z+=.6)box(0,.004,z,24,.006,.009,metal);for(let x=-11.4;x<12;x+=.6)box(x,.005,-4.5,.008,.006,9,metal);
 for(let side of [-1,1]){box(side*3.45,1.4,0,3.1,2.8,.38,stuccoWarm);box(side*8.5,4.4,.5,6.8,8.8,1.2,side<0?stuccoCool:stuccoWarm);}
 box(0,5.6,.1,10,5.6,.5,stuccoWarm);for(let y of [2.8,5.6,8.4])box(0,y,-.22,10,.12,.2,wood);
 for(let y of [1.6,4.15,6.95])for(let x of [-8.8,-5.9,-3.0,0,3,5.9,8.8]){if(y<2&&Math.abs(x)<1.8)continue;box(x,y,-.25,1.18,1.70,.12,wood);box(x,y,-.33,1.03,1.51,.035,windowMat);box(x,y,-.36,.04,1.51,.025,metal);box(x,y,-.36,1.03,.04,.025,metal);box(x,y-.88,-.35,1.30,.10,.28,wood);if(y>3&&Math.abs(x)<4){box(x,y-.84,-.58,1.5,.12,.90,metal);for(let i=0;i<7;i++)box(x-.65+i*.215,y-.32,-1.0,.025,1.0,.025,metal);box(x,y+.18,-1.0,1.45,.035,.04,metal);}}
 for(let x of [-1.96,1.96])box(x,1.33,-.15,.22,2.66,.23,wood);box(0,2.69,-.17,4.15,.23,.25,wood);
 // Small world-space house number, not a floating title.
 box(-2.19,1.82,-.28,.34,.42,.035,metal);box(-2.19,1.94,-.31,.19,.025,.012,paper);box(-2.13,1.82,-.31,.026,.25,.012,paper,.2,[-2.13,1.82,-.31]);
 for(let x of [-4.6,4.6]){box(x,2.0,-3.2,.075,4,.075,metal);box(x,3.91,-2.86,.10,.10,.70,metal);box(x,3.84,-2.48,.36,.10,.38,warmLamp);}
 box(-4.8,1.1,-.4,.07,2.2,.10,rust);for(let y=0;y<8.3;y+=.65)box(4.75,y,-.30,.075,.60,.075,metal);
 for(let x of [-7,6.8]){box(x,.22,-1.0,.75,.44,.75,wood);ellipsoid([x,.72,-1.0],[.38,.55,.32],lower);}
 return new Float32Array(T);
}
function streetCamera(t){if(t<1.7)return {eye:[-5.6,2.4,-8],target:[0,2.7,-.5]};let r=streetRoute(t),e=t<13?[-.4,1.60,-2.9]:t<21?[.45,1.65,-3.7]:[-1.0,1.64,-3.5],target=[r.x,1.31,r.z];if(t>=32)e=[-.65,1.65,lerp(-4.15,-1.8,smooth((t-32)/4))],target=[r.x,1.3,r.z];e[0]+=.005*Math.sin(t*3);e[1]+=.003*Math.sin(t*4);return {eye:e,target};}
function frameStreet(n){let t=n/FPS,R=new RenderRealista(W,H),C=streetCamera(t);R.time=t;R.cam(C.eye,C.target,1.13);R.sunCol=[.025,.035,.055];R.skyCol=[.09,.12,.17];R.floorCol=[.04,.035,.025];R.fogMax=.15;R.fogNear=20;R.fogFar=45;R.fogCol=[.02,.035,.055];R.pointLights=[{x:-4.6,y:3.75,z:-2.48,r:.9,g:.62,b:.32,radius:9},{x:2.7,y:3.2,z:-1.4,r:.48,g:.40,b:.27,radius:7},{x:C.eye[0],y:C.eye[1],z:C.eye[2],r:.37,g:.40,b:.43,radius:6}];let r=route(t);R.shadows=[{x:r.x,z:r.z,rx:.32,rz:.25,yMax:.10,strength:.37}];R.gradBg([9,17,31],[17,29,43],[29,36,43]);R.meshPBR(streetWorld(t),mats,{cullBack:false});companion(t,R);let cv=new Canvas(W,H);R.blitInto(cv);cv.savePNG(O+'/frames/f'+String(n).padStart(5,'0')+'.png');}
function frame(n){G=n/FPS;OUTSIDE=G<INTRO;if(OUTSIDE)frameStreet(n);else frameInterior(storyTime(G),n);}
if(process.argv.includes('--preview'))for(let g of [1,4,9,15,18,23,27,31,33,34.5,35.5,38,44,48,53,59,66,71.5,87,96,100,104,108,115,129,135,142,146.5,148.6])frame(Math.round(g*FPS));else if(process.argv.includes('--qa')){let samples=[];for(let g of [4,9,23,27,44,48,53,100,104,108,129,135]){G=g;OUTSIDE=g<INTRO;let t=OUTSIDE?g:storyTime(g),r=route(t),C=OUTSIDE?streetCamera(t):camera(t),a=acting(t,C),desired=Math.atan2(C.eye[0]-r.x,C.eye[2]-r.z);samples.push({t:g,head_error_radians:Math.abs(angleDiff(a.bodyYaw+a.headYaw,desired)),speaker:(speechAt(g)||{}).speaker});}if(samples.some(s=>s.speaker==='Dani'&&s.head_error_radians>.15))throw Error('Speaking actor not facing camera');fs.writeFileSync(O+'/acting-qa.json',JSON.stringify({duration:TOTAL,frames:TOTAL*FPS,look_at_samples:samples,rooftop_reached:false,limitations:'Sampled yaw targets, not full eye gaze, facial rig or mesh collision.'},null,2));console.log('Acting target checks OK');}else for(let n=+(process.argv[2]||0),end=+(process.argv[3]||TOTAL*FPS);n<end;n++){frame(n);if(n%240===0)console.log('frame',n);}
