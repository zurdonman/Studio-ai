const mouthEnvelope=fs.existsSync('video/out/rec-directo-calle/mouth.json')?JSON.parse(fs.readFileSync('video/out/rec-directo-calle/mouth.json')):[];
const human=loadGLBPBR(path.resolve('Code to vídeo/motor-escenarios-ab/episodio-07-vecinos-7b/assets/paco_dad.glb'),{materials:mats});
for(let m of mats){if(m.name==='shirt_white'){m.col=[.045,.08,.095];m.texId=4;}if(m.name==='pants_green')m.col=[.045,.05,.055];if(m.name==='hair_brown')m.col=[.015,.012,.009];}
const pantsMat=mats.findIndex(m=>m.name==='pants_green');
const moves=[[0,12,2,10],[12,16,10,11.5],[16,28,11.5,17],[28,32,17,18],[32,44,18,22],[44,48,22,22],[48,52,22,17],[52,61,17,11.5],[61,64,11.5,.65],[64,80,.65,.65],[80,88,.65,11.5],[88,96,11.5,19],[96,112,19,29],[112,116,29,29.98],[116,120,29.98,29.98]];
function height(z){if(z<12)return 0;if(z<15.92)return Math.min(2.8,Math.floor((z-12)/.28+1)*.2);if(z<24)return 2.8;if(z<27.92)return Math.min(5.6,2.8+Math.floor((z-24)/.28+1)*.2);return 5.6;}
function routeInside(t){t=Math.max(0,Math.min(119.999,t));let s=moves.find(s=>t>=s[0]&&t<s[1])||moves.at(-1),q=clamp((t-s[0])/(s[1]-s[0])),z=lerp(s[2],s[3],q);return {x:.38,z,y:height(z),yaw:s[3]<s[2]?Math.PI:0,walk:s[3]!==s[2],speed:Math.abs(s[3]-s[2])/(s[1]-s[0])};}
function feet(t,side){let speed=route(t).speed,cycle=Math.max(.30,Math.min(.72,.85/Math.max(.01,speed))),offset=side<0?0:cycle/2,k=Math.floor((t+offset)/cycle),u=(t+offset)/cycle-k,ct=k*cycle-offset;function point(v){let r=route(v),z=r.z;for(let start of [12,24])if(z>=start&&z<start+3.92)z=start+(Math.floor((z-start)/.28)+.5)*.28;return [r.x+side*.13*Math.cos(r.yaw),height(z)+.04,z];}let a=point(ct+cycle*.30),b=point(ct+cycle*1.30);if(u<.58)return a;let q=(u-.58)/.42,p=mix(a,b,smooth(q));p[1]+=.23*Math.sin(q*Math.PI);p[1]=Math.max(p[1],height(p[2])+.04);return p;}
function limb(src,srcA,srcB,A,B){let out=src.slice(),u=sub(srcB,srcA),v=sub(B,A),len=Math.hypot(...u),L=Math.hypot(...v);u=u.map(x=>x/len);v=v.map(x=>x/L);let U=[1,0,0],V=[0,-v[2],v[1]],vl=Math.hypot(...V)||1;V=V.map(x=>x/vl);for(let i=0;i<out.length;i+=19)for(let j=0;j<3;j++){let o=i+j*6,p=sub([src[o],src[o+1],src[o+2]],srcA),along=p.reduce((s,x,k)=>s+x*u[k],0),radZ=p[2];let r=add(A,add(v.map(x=>x*along*L/len),[p[0],V[1]*radZ,V[2]*radZ]));out[o]=r[0];out[o+1]=r[1];out[o+2]=r[2];}return out;}
function companion(t,R){let r=route(t),root=[r.x,r.y,r.z],yaw=r.yaw;
 if(r.walk)for(let side of [-1,1]){let f=feet(t,side),dh=(f[0]-root[0]-side*.13*Math.cos(yaw))**2+(f[2]-root[2])**2;root[1]=Math.min(root[1],f[1]+Math.sqrt(Math.max(.04,.78*.78-dh))-.78);}
 const perf=acting(t,R);yaw=perf.bodyYaw;root[1]+=.003*Math.sin(G*2.2);
 for(let [name,part] of Object.entries(human.parts)){
  if(name.startsWith('leg_')||name==='shoes_paco')continue;let a=part.tris.slice();
  for(let i=0;i<a.length;i+=19)for(let j=0;j<3;j++){let o=i+j*6;if(/head|eye|pupil|hair|mouth/.test(name)){a[o]*=.76;a[o+1]=1.53+(a[o+1]-1.53)*.76;a[o+2]*=.76;if(name==='mouth_paco')a[o+1]=1.496+(a[o+1]-1.496)*(1+1.5*(mouthEnvelope[Math.min(mouthEnvelope.length-1,Math.floor(G*24))]||0));}else {a[o]*=.77;a[o+2]*=.72;}}
  if(/head|eye|pupil|hair|mouth/.test(name))a=transformTrisPBR(a,{ry:perf.headYaw,rx:perf.headPitch,py:1.53});
  if(name.startsWith('arm'))a=shapeArm(a,name.endsWith('l')?-1:1,t,r);
  R.meshPBR(transformTrisPBR(a,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});
  if(name.startsWith('arm')){let side=name.endsWith('l')?-1:1,h=armPoint(side,t,r),save=T;T=[];ellipsoid(h,[.052,.065,.038],skin);if(side===-1){ellipsoid(add(h,[0,0,.075]),[.027,.028,.11],metal);ellipsoid(add(h,[0,0,.17]),[.026,.026,.012],lamp);}let hand=new Float32Array(T);T=save;R.meshPBR(transformTrisPBR(hand,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});}
 }
 faceDetails(t,R,root,yaw,perf);
 // Two-bone legs: planted contacts sampled from the route, including each stair tread.
 for(let side of [-1,1]){let f=r.walk?feet(t,side):[root[0]+side*.13*Math.cos(yaw),root[1]+.04,root[2]],local=rotate(sub(f,root),-yaw),hip=[side*.13,.78,0],d=sub(local,hip),dist=Math.min(.77,Math.hypot(...d)),mid=mix(hip,local,.5),bend=Math.sqrt(Math.max(0,.40*.40-dist*dist/4));mid[2]+=bend;
  for(let [A,B] of [[hip,mid],[mid,add(local,[0,.06,0])]]){let verts=[];let save=T;T=[];for(let k=0;k<12;k++){let a=k*Math.PI/6,b=(k+1)*Math.PI/6;let A=[.083*Math.cos(a),0,.083*Math.sin(a)],B=[.083*Math.cos(b),0,.083*Math.sin(b)],C=[B[0],1,B[2]],D=[A[0],1,A[2]];tri(A,B,C,pantsMat);tri(A,C,D,pantsMat);}verts=new Float32Array(T);T=save;R.meshPBR(transformTrisPBR(limb(verts,[0,0,0],[0,1,0],B,A),{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});}
  let save=T;T=[];box(...f,.15,.08,.24,black);let shoe=new Float32Array(T);T=save;R.meshPBR(shoe,mats,{cullBack:false});
 }
}
function handle(x,y,z,angle){let start=T.length;box(x,y,z,.24,.045,.06,metal);let c=Math.cos(angle),s=Math.sin(angle);for(let i=start;i<T.length;i+=19)for(let j=0;j<3;j++){let o=i+j*6,px=T[o]-x,py=T[o+1]-y,nx=T[o+3],ny=T[o+4];T[o]=x+px*c-py*s;T[o+1]=y+px*s+py*c;T[o+3]=nx*c-ny*s;T[o+4]=nx*s+ny*c;}}
function world(t){T=[];
 // One physically connected building: ground hall, first flight, first floor, second flight.
 for(let [a,b,y] of [[0,12,0],[15.92,24,2.8],[27.92,31,5.6]]){box(0,y-.12,(a+b)/2,3.6,.24,b-a,floor);box(0,y+3,(a+b)/2,3.8,.15,b-a,ceiling);for(let x of [-1.9,1.9]){let spans=x<0&&y===2.8?[[a,19.75],[20.65,b]]:[[a,b]];for(let [u,v] of spans){box(x,y+1.45,(u+v)/2,.18,3,v-u,wall);box(x-Math.sign(x)*.1,y+.55,(u+v)/2,.02,1.1,v-u,lower);box(x-Math.sign(x)*.12,y+.10,(u+v)/2,.04,.15,v-u,wood);}if(x<0&&y===2.8)box(x,y+2.6,20.2,.18,.8,.90,wall);}for(let z=a+1;z<b;z+=2.5)box(0,y+2.86,z,.7,.05,.2,lamp);}
 for(let start of [12,24]){let base=start===12?0:2.8;for(let i=0;i<14;i++){let z=start+i*.28,h=base+(i+1)*.2;box(0,h-.12,z+.14,3.6,.24,.28,floor);box(0,h+.006,z+.03,3.6,.012,.035,metal);box(0,h+3,z+.14,3.8,.15,.30,ceiling);for(let x of [-1.85,1.85]){box(x,h+1.1,z+.14,.12,2.5,.3,wall);box(x*.86,h+.5,z+.14,.035,1,.035,metal);box(x*.86,h+1,z+.14,.055,.055,.32,metal);}}}
 for(let z of [4,8,18,22,29.8]){let y=height(z);for(let x of [-1.78,1.78]){box(x,y+1.1,z,.08,2.2,.9,wood);box(x-Math.sign(x)*.05,y+1.1,z,.035,2.05,.74,lower);box(x-Math.sign(x)*.1,y+1.02,z+.25,.09,.04,.12,metal);}}
 for(let z of [5,9,18,22,29]){let y=height(z);box(-1.78,y+1.55,z,.025,.38,.24,paper);for(let k=0;k<4;k++)box(-1.758,y+1.65-k*.055,z,.008,.009,.17,metal);}
 for(let z of [6,20]){let y=height(z);box(1.70,y+.75,z,.18,.65,.20,rust);box(1.70,y+1.12,z,.12,.08,.13,metal);}
 for(let z=1;z<30;z+=.65){let y=height(z);if(!(z>=12&&z<15.92)&&!(z>=24&&z<27.92))box(0,y+.003,z,3.6,.005,.009,metal);}
 // Damp descending footprints and a wall-mounted plan establish the dialogue clues.
 for(let i=1;i<12;i++){let z=12+(i+.5)*.28,x=i%2?-.45:-.72,y=height(z)+.008;ellipsoid([x,y,z],[.07,.006,.105],stain);ellipsoid([x,y,z+.13],[.05,.006,.05],stain);}
 box(-1.785,1.55,2.8,.025,.6,.46,paper);for(let y of [1.36,1.55,1.74]){box(-1.765,y,2.80,.008,.012,.34,metal);box(-1.76,y+.06,2.94,.008,.12,.009,metal);}
 // Entrance remains visible, then visibly acquires crossed iron bars: no route through it.
 entryLeaves();box(0,2.65,.12,.75,.2,.08,exit);
 if(t>=62){for(let y of [.8,1.5])box(0,y,.19,3.6,.13,.12,metal);box(.1,1.15,.29,.22,.32,.15,rust);}
 // Second-floor door stays shut at the cliffhanger; no rooftop or exterior scene.
 box(0,6.75,30.5,3.6,2.3,.13,wood);handle(.65,6.65,30.40,t>117.6?.45*Math.sin((t-117.6)*3):0);
 // First-floor supernatural door moves independently; it does not block the stair route.
 box(-2.65,2.68,20.2,1.5,.24,.9,floor);box(-3.4,4.2,20.2,.15,2.8,1.0,black);for(let z of [19.69,20.71])box(-2.65,4.2,z,1.5,2.8,.12,wall);
 let a=t>35&&t<43?.9*Math.sin((t-35)/8*Math.PI):0;box(-1.8,3.95,20.2,.08,2.2,.9,wood,a,[-1.8,2.8,19.75]);
 return new Float32Array(T);
}
function cameraInside(t){let r=route(t),dir=r.yaw===0?1:-1,shot=Math.floor(t/4)%4,off=shot===0?1.3:shot===1?-1.8:shot===2?2.4:-.7,z=Math.max(1.2,Math.min(30,r.z+dir*off));let y=height(z)+1.66,e=[shot===0?-1.25:-.8,y,z],target=[r.x,r.y+1.03,r.z];
 if(shot===3){target=[0,r.y+1.55,r.z+dir*4];e[0]=-.95;}
 if(t>=36&&t<40){e=[.6,4.45,18.7];target=[-1.9,3.9,20.3];}
 if(t>=41&&t<42){e=[-.9,4.45,19.4];target=[-.6,4.2,23];}
 if(t>=64&&t<72){e=[-.85,1.6,2.9];target=[.25,1.05,.1];}
 if(t>=72&&t<80){e=[-1.15,1.68,2.3];target=[.38,1.27,.65];}
 if(t>=92&&t<93){e=[-.9,4.2,16.4];target=[-.7,1.4,11];}
 if(t>=112&&t<116){e=[-1.05,7.23,30.0];target=[.38,6.95,29];}
 if(t>=116){e=[-.55,6.93,30.05];target=[.65,6.65,30.4];}
 e[1]+=(r.walk?.012:.003)*Math.sin(t*14);return {eye:e,target};}
function frameInterior(t,n){let R=new RenderRealista(W,H),C=camera(t);R.time=t;R.cam(C.eye,C.target,1.13);R.sunCol=[.02,.025,.02];R.skyCol=[.065,.075,.06];R.floorCol=[.02,.022,.02];R.fogMax=.12;R.fogNear=10;R.fogFar=28;R.fogCol=[.01,.017,.014];let y=height(C.eye[2]);R.pointLights=[{x:C.eye[0],y:C.eye[1],z:C.eye[2],r:.85,g:.85,b:.73,radius:7},{x:0,y:y+2.8,z:C.eye[2]+3,r:.35,g:.4,b:.3,radius:5}];R.shadows=[-1,1].map(side=>{let f=route(t).walk?feet(t,side):[.38+side*.13,height(route(t).z)+.04,route(t).z];return {x:f[0],z:f[2],rx:.16,rz:.18,yMax:f[1]+.035,strength:.48};});R.gradBg([7,13,11],[10,17,14],[9,14,12]);R.meshPBR(world(t),mats,{cullBack:false});companion(t,R);
 if(t>41&&t<42||t>92&&t<93){let z=t<50?23:11;R.meshPBR(transformTrisPBR(entity.allTris,{ry:Math.PI,tx:-.7,ty:height(z),tz:z}),mats,{cullBack:false});}
 let cv=new Canvas(W,H);R.blitInto(cv);cv.savePNG(O+'/frames/f'+String(n).padStart(5,'0')+'.png');}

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
