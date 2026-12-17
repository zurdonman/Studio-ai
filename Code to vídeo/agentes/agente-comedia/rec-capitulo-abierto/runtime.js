const mouthEnvelope=fs.existsSync('video/out/rec-capitulo-abierto/mouth.json')?JSON.parse(fs.readFileSync('video/out/rec-capitulo-abierto/mouth.json')):[];
const human=loadGLBPBR(path.resolve('Code to vídeo/motor-escenarios-ab/episodio-07-vecinos-7b/assets/paco_dad.glb'),{materials:mats});
for(let m of mats){if(m.name==='shirt_white'){m.col=[.045,.08,.095];m.texId=4;}if(m.name==='pants_green')m.col=[.045,.05,.055];if(m.name==='hair_brown')m.col=[.015,.012,.009];}
const pantsMat=mats.findIndex(m=>m.name==='pants_green');
const moves=[[0,12,2,10],[12,16,10,11.5],[16,28,11.5,17],[28,32,17,18],[32,44,18,22],[44,48,22,22],[48,52,22,17],[52,61,17,11.5],[61,64,11.5,.65],[64,80,.65,.65],[80,88,.65,11.5],[88,96,11.5,19],[96,112,19,29],[112,116,29,29.98],[116,120,29.98,29.98]];
function height(z){if(z<12)return 0;if(z<15.92)return Math.min(2.8,Math.floor((z-12)/.28+1)*.2);if(z<24)return 2.8;if(z<27.92)return Math.min(5.6,2.8+Math.floor((z-24)/.28+1)*.2);return 5.6;}
function route(t){t=Math.max(0,Math.min(119.999,t));let s=moves.find(s=>t>=s[0]&&t<s[1])||moves.at(-1),q=clamp((t-s[0])/(s[1]-s[0])),z=lerp(s[2],s[3],q);return {x:.38,z,y:height(z),yaw:s[3]<s[2]?Math.PI:0,walk:s[3]!==s[2],speed:Math.abs(s[3]-s[2])/(s[1]-s[0])};}
function feet(t,side){let speed=route(t).speed,cycle=Math.max(.30,Math.min(.72,.85/Math.max(.01,speed))),offset=side<0?0:cycle/2,k=Math.floor((t+offset)/cycle),u=(t+offset)/cycle-k,ct=k*cycle-offset;function point(v){let r=route(v),z=r.z;for(let start of [12,24])if(z>=start&&z<start+3.92)z=start+(Math.floor((z-start)/.28)+.5)*.28;return [r.x+side*.13*Math.cos(r.yaw),height(z)+.04,z];}let a=point(ct+cycle*.30),b=point(ct+cycle*1.30);if(u<.58)return a;let q=(u-.58)/.42,p=mix(a,b,smooth(q));p[1]+=.23*Math.sin(q*Math.PI);p[1]=Math.max(p[1],height(p[2])+.04);return p;}
function limb(src,srcA,srcB,A,B){let out=src.slice(),u=sub(srcB,srcA),v=sub(B,A),len=Math.hypot(...u),L=Math.hypot(...v);u=u.map(x=>x/len);v=v.map(x=>x/L);let U=[1,0,0],V=[0,-v[2],v[1]],vl=Math.hypot(...V)||1;V=V.map(x=>x/vl);for(let i=0;i<out.length;i+=19)for(let j=0;j<3;j++){let o=i+j*6,p=sub([src[o],src[o+1],src[o+2]],srcA),along=p.reduce((s,x,k)=>s+x*u[k],0),radZ=p[2];let r=add(A,add(v.map(x=>x*along*L/len),[p[0],V[1]*radZ,V[2]*radZ]));out[o]=r[0];out[o+1]=r[1];out[o+2]=r[2];}return out;}
function companion(t,R){let r=route(t),root=[r.x,r.y,r.z],yaw=r.yaw;
 if(r.walk)for(let side of [-1,1]){let f=feet(t,side),dh=(f[0]-root[0]-side*.13*Math.cos(yaw))**2+(f[2]-root[2])**2;root[1]=Math.min(root[1],f[1]+Math.sqrt(Math.max(.04,.78*.78-dh))-.78);}
 if(!r.walk)yaw=t>=64&&t<80?Math.PI:t>=116?0:Math.atan2(R.eye[0]-r.x,R.eye[2]-r.z);
 for(let [name,part] of Object.entries(human.parts)){
  if(name.startsWith('leg_')||name==='shoes_paco')continue;let a=part.tris.slice();
  for(let i=0;i<a.length;i+=19)for(let j=0;j<3;j++){let o=i+j*6;if(/head|eye|pupil|hair|mouth/.test(name)){a[o]*=.76;a[o+1]=1.53+(a[o+1]-1.53)*.76;a[o+2]*=.76;if(name==='mouth_paco')a[o+1]=1.496+(a[o+1]-1.496)*(1+3*(mouthEnvelope[Math.min(mouthEnvelope.length-1,Math.floor(t*24))]||0));}else {a[o]*=.77;a[o+2]*=.72;}}
  if(name.startsWith('arm')){let side=name.endsWith('l')?-1:1,angle=r.walk?Math.sin(t*2*Math.PI/.62+side*Math.PI/2)*.28:0;if(t>=65&&t<79&&side===1)angle=-1.15; if(t>=115&&side===1)angle=-.95*(1-smooth((t-117)/.6));a=transformTrisPBR(a,{rx:angle,py:1.35});}
  R.meshPBR(transformTrisPBR(a,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});
  if(name.startsWith('arm')){let side=name.endsWith('l')?-1:1,angle=r.walk?Math.sin(t*2*Math.PI/.62+side*Math.PI/2)*.28:0;if(t>=65&&t<79&&side===1)angle=-1.15;if(t>=115&&side===1)angle=-.95*(1-smooth((t-117)/.6));let h=[side*.223,1.35-.51*Math.cos(angle),-.51*Math.sin(angle)],save=T;T=[];ellipsoid(h,[.052,.065,.038],skin);let hand=new Float32Array(T);T=save;R.meshPBR(transformTrisPBR(hand,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});}
 }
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
 box(0,1.2,.05,3.6,2.4,.16,wood);box(0,2.65,.12,.75,.2,.08,exit);box(.16,1.1,.16,.24,.045,.075,metal,t>=65&&t<79?.07*Math.sin(t*10):0,[.16,1.1,.16]);
 if(t>=62){for(let y of [.8,1.5])box(0,y,.19,3.6,.13,.12,metal);box(.1,1.15,.29,.22,.32,.15,rust);}
 // Second-floor door stays shut at the cliffhanger; no rooftop or exterior scene.
 box(0,6.75,30.5,3.6,2.3,.13,wood);handle(.65,6.65,30.40,t>117.6?.45*Math.sin((t-117.6)*3):0);
 // First-floor supernatural door moves independently; it does not block the stair route.
 box(-2.65,2.68,20.2,1.5,.24,.9,floor);box(-3.4,4.2,20.2,.15,2.8,1.0,black);for(let z of [19.69,20.71])box(-2.65,4.2,z,1.5,2.8,.12,wall);
 let a=t>35&&t<43?.9*Math.sin((t-35)/8*Math.PI):0;box(-1.8,3.95,20.2,.08,2.2,.9,wood,a,[-1.8,2.8,19.75]);
 return new Float32Array(T);
}
function camera(t){let r=route(t),dir=r.yaw===0?1:-1,shot=Math.floor(t/4)%4,off=shot===0?1.3:shot===1?-1.8:shot===2?2.4:-.7,z=Math.max(1.2,Math.min(30,r.z+dir*off));let y=height(z)+1.66,e=[shot===0?-1.25:-.8,y,z],target=[r.x,r.y+1.03,r.z];
 if(shot===3){target=[0,r.y+1.55,r.z+dir*4];e[0]=-.95;}
 if(t>=36&&t<40){e=[.6,4.45,18.7];target=[-1.9,3.9,20.3];}
 if(t>=41&&t<42){e=[-.9,4.45,19.4];target=[-.6,4.2,23];}
 if(t>=64&&t<72){e=[-.85,1.6,2.9];target=[.25,1.05,.1];}
 if(t>=72&&t<80){e=[-1.15,1.68,2.3];target=[.38,1.27,.65];}
 if(t>=92&&t<93){e=[-.9,4.2,16.4];target=[-.7,1.4,11];}
 if(t>=112&&t<116){e=[-1.05,7.23,30.0];target=[.38,6.95,29];}
 if(t>=116){e=[-.55,6.93,30.05];target=[.65,6.65,30.4];}
 e[1]+=(r.walk?.012:.003)*Math.sin(t*14);return {eye:e,target};}
function frameChapter(n){let t=n/FPS,R=new RenderRealista(W,H),C=camera(t);R.time=t;R.cam(C.eye,C.target,1.13);R.sunCol=[.02,.025,.02];R.skyCol=[.065,.075,.06];R.floorCol=[.02,.022,.02];R.fogMax=.12;R.fogNear=10;R.fogFar=28;R.fogCol=[.01,.017,.014];let y=height(C.eye[2]);R.pointLights=[{x:C.eye[0],y:C.eye[1],z:C.eye[2],r:.85,g:.85,b:.73,radius:7},{x:0,y:y+2.8,z:C.eye[2]+3,r:.35,g:.4,b:.3,radius:5}];R.shadows=[-1,1].map(side=>{let f=route(t).walk?feet(t,side):[.38+side*.13,height(route(t).z)+.04,route(t).z];return {x:f[0],z:f[2],rx:.16,rz:.18,yMax:f[1]+.035,strength:.48};});R.gradBg([7,13,11],[10,17,14],[9,14,12]);R.meshPBR(world(t),mats,{cullBack:false});companion(t,R);
 if(t>41&&t<42||t>92&&t<93){let z=t<50?23:11;R.meshPBR(transformTrisPBR(entity.allTris,{ry:Math.PI,tx:-.7,ty:height(z),tz:z}),mats,{cullBack:false});}
 let cv=new Canvas(W,H);R.blitInto(cv);cv.savePNG(O+'/frames/f'+String(n).padStart(5,'0')+'.png');}
if(process.argv.includes('--qa')){let minFoot=100,minCamera=100,maxZ=0;for(let n=0;n<2880;n++){let t=n/24,r=route(t),c=camera(t);if(!c.eye.every(Number.isFinite))throw Error('camera NaN');minCamera=Math.min(minCamera,1.8-Math.abs(c.eye[0]));maxZ=Math.max(maxZ,r.z,c.eye[2]);for(let side of [-1,1]){let f=feet(t,side);minFoot=Math.min(minFoot,f[1]-.04-height(f[2]));}}if(minFoot<-.0001||minCamera<0||maxZ>31)throw Error('Blocking assertion failed');let q={duration:120,frames:2880,minimum_foot_anchor_clearance:minFoot,minimum_camera_side_clearance:minCamera,maximum_traversal_z:maxZ,rooftop_reached:false,limitations:'Anchor checks, not full mesh collision or audiovisual review.'};fs.writeFileSync(O+'/blocking-qa.json',JSON.stringify(q,null,2));console.log(q);}else if(process.argv.includes('--preview'))for(let t of [2,6,10,14,18,22,26,30,34,38,41.5,46,50,54,58,62,66,70,74,78,82,86,90,92.5,98,102,106,110,114,118])frameChapter(Math.round(t*FPS));else for(let n=+(process.argv[2]||0),end=+(process.argv[3]||2880);n<end;n++){frameChapter(n);if(n%240===0)console.log(n);}
