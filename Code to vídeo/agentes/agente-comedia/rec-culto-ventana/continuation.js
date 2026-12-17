// New connected upper-floor geography. Coordinates continue beyond z=30.5.
const CULT_DURATION=118;
function cultRoute(t){
 const keys=[[0,.38,29.98],[6,.38,32],[23,.38,34],[28,-3.3,34],[37,-6.8,34],[45,-5.9,38],[52,-5.8,37.8],[72,-5.8,36.7],[82,-6.8,43],[91,-6.8,47],[118,-6.8,47]];
 let i=keys.findIndex((k,i)=>i<keys.length-1&&t>=k[0]&&t<keys[i+1][0]);if(i<0)i=keys.length-2;let a=keys[i],b=keys[i+1],q=clamp((t-a[0])/(b[0]-a[0])),x=lerp(a[1],b[1],q),z=lerp(a[2],b[2],q),walk=a[1]!==b[1]||a[2]!==b[2];if(t>=54&&t<=72){let p=smooth((t-55)/15);x=lerp(-7.45,-6.8,p);z=lerp(37.4,35.95,p)+.82;}return {x,z,y:z>=35?8:cultHeight(x),yaw:Math.atan2(b[1]-a[1],b[2]-a[2]),walk,speed:Math.hypot(b[1]-a[1],b[2]-a[2])/(b[0]-a[0])};
}
function cultHeight(x){return 5.6+Math.max(0,Math.min(2.4,Math.floor((-x-3.4)/.28)*.2));}
function cultRoom(t){T=[];
 // Original threshold, congregation room and opening door.
 box(0,5.47,34,5.8,.25,7.2,floor);box(0,8.7,34,5.8,.18,7.2,ceiling);
 for(let x of [-2.9,2.9]){if(x>0)box(x,7.05,34,.18,3.1,7.2,wall);else for(let z of [31.65,36.25])box(x,7.05,z,.18,3.1,2.3,wall);}
 box(0,7.05,37.6,5.8,3.1,.18,wall);
 for(let x of [-2.25,2.25])box(x,7.05,30.5,1.3,3.1,.18,wall);
 let angle=-1.48*smooth(t/5);box(0,6.75,30.5,3.6,2.3,.13,wood,angle,[-1.8,5.6,30.5]);
 // Altar, candles and an inverted geometric emblem, all physical scene objects.
 box(0,6.02,36.75,2.2,.84,.75,wood);box(0,6.46,36.75,2.4,.08,.9,rust);
 box(0,7.55,37.45,.10,1.25,.10,rust);box(0,7.25,37.45,.75,.10,.10,rust);
 for(let x of [-.9,-.45,.45,.9]){box(x,6.65,36.7,.055,.35,.055,paper);ellipsoid([x,6.86,36.7],[.028,.065,.028],lamp);}
 // Wooden jamb and leaf for the FIRST LEFT door; opens before the escape crosses it.
 for(let z of [33.1,34.9])box(-2.93,6.75,z,.15,2.3,.13,wood);box(-2.93,7.92,34,.16,.13,1.94,wood);
 let leftOpen=1.48*smooth((t-23)/2);box(-2.93,6.7,34,.10,2.2,1.8,wood,leftOpen,[-2.93,5.6,33.1]);
 // First doorway on the left opens directly onto a rising flight.
 for(let i=0;i<12;i++){let x=-3.4-i*.28,y=5.6+(i+1)*.2;box(x,y-.1,34,.28,.2,1.7,floor);for(let z of [33.05,34.95])box(x,y+1.4,z,.29,2.8,.15,wall);}
 // Upper room, its entry and the corridor beyond.
 box(-6.8,7.88,39.55,3.2,.24,8.9,floor);box(-6.8,7.88,34.55,1.6,.24,1.1,floor);box(-6.8,10.9,39,3.4,.18,10,ceiling);
 box(-8.45,9.45,39,.18,3,10,wall);box(-5.15,9.45,39.6,.18,3,8.8,wall);
 for(let x of [-8.15,-5.45])box(x,9.45,35.5,.6,3,.18,wall);
 let close=smooth((t-51)/3),doorAng=1.45*(1-close);box(-6.8,9.12,35.5,2.1,2.24,.12,wood,doorAng,[-7.85,8,35.5]);
 // Cabinet slides sideways and then forward; no teleport to final barricade.
 let push=smooth((t-55)/15),cx=lerp(-7.45,-6.8,push),cz=lerp(37.4,35.95,push);
 box(cx,9.02,cz,1.8,2.04,.64,wood);box(cx,10.08,cz,1.9,.1,.72,wood);for(let side of [-1,1]){box(cx+side*.36,9.05,cz-.34,.68,1.85,.04,lower);box(cx+side*.07,9.05,cz-.38,.035,.15,.04,metal);}
 // Corridor with several doors and a real opening at the far window.
 box(-6.8,7.88,46,3.2,.24,4,floor);box(-6.8,10.9,46,3.4,.18,4,ceiling);
 for(let x of [-8.45,-5.15]){box(x,9.45,46,.18,3,4,wall);for(let z of [44.6,46.4]){box(x-Math.sign(x+6.8)*.12,9.1,z,.08,2.2,.85,wood);box(x-Math.sign(x+6.8)*.18,9.05,z+.22,.08,.04,.10,metal);}}
 for(let x of [-8.15,-5.45])box(x,9.45,48,.6,3,.18,wall);box(-6.8,8.4,48,2.1,.8,.18,wall);box(-6.8,10.65,48,2.1,.5,.18,wall);for(let x of [-7.85,-5.75])box(x,9.6,47.98,.10,1.9,.22,wood);box(-6.8,8.85,47.95,2.3,.10,.35,wood);
 for(let z of [38,42,46])box(-6.8,10.75,z,.65,.06,.25,lamp);
 return new Float32Array(T);
}
function congregation(t,R){let turn=smooth((t-17)/1.2);for(let j=0;j<6;j++){let x=(j%3-1)*1.3,z=34.9+Math.floor(j/3)*1.1,y=5.6;let save=T;T=[];
 // Robes and bent legs distinguish kneeling congregation from running companion.
 ellipsoid([0,.64,0],[.32,.57,.25],cloth);ellipsoid([0,1.24,.02],[.18,.23,.17],skin);box(-.12,.15,.22,.18,.22,.50,cloth);box(.12,.15,.22,.18,.22,.50,cloth);ellipsoid([-.12,.88,.27],[.10,.12,.10],skin);ellipsoid([.12,.88,.27],[.10,.12,.10],skin);
 for(let side of [-1,1])ellipsoid([side*.067,1.28,.174],[.027,.020,.018],t>=17?exit:black);
 let a=new Float32Array(T);T=save;R.meshPBR(transformTrisPBR(a,{ry:Math.PI*turn,tx:x,ty:y,tz:z}),mats,{cullBack:false});}}
function cultCamera(t){let r=cultRoute(t);if(t<5)return {eye:[-.9,7.22,28.7+t*.25],target:[0,6.9,32]};if(t<24)return {eye:[-.9,7.2,31.7+Math.min(1.3,(t-5)*.08)],target:[0,6.75,36]};if(t<37)return {eye:[r.x+1.3,r.y+1.65,34.55],target:[r.x,r.y+1.15,34]};if(t<54)return {eye:[-5.6,9.7,41],target:[r.x,r.y+1.0,r.z]};if(t<73)return {eye:[-5.7,9.7,40.4],target:[r.x,9.0,r.z-.4]};if(t<91)return {eye:[-7.8,9.65,r.z-1.3],target:[-6.8,9.15,r.z]};return {eye:[-7.8,9.65,45.5],target:[-6.8,9.3,47]};}
