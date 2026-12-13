'use strict';
// Original procedural sitcom. Reuses the repository's CPU near-plane rasterizer.
const fs=require('fs'),path=require('path');
const {Render,Canvas}=require('../../motor-escenarios-ab/lib-clipping');
const O=path.resolve('video/out/baja'), plan=JSON.parse(fs.readFileSync(O+'/timeline.json'));
const W=640,H=360,FPS=24;let tris=[];
const skin=[237,173,125],hair=[66,39,29],blue=[40,111,153],dark=[28,35,48];
function tri(a,b,c,col){tris.push(...a,...b,...c,...col)}
function box(x,y,z,a,b,c,col){let p=[];for(let k=0;k<8;k++)p.push([x+((k&1)?a:-a)/2,y+((k&2)?b:-b)/2,z+((k&4)?c:-c)/2]);for(const q of [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]){tri(p[q[0]],p[q[1]],p[q[2]],col);tri(p[q[0]],p[q[2]],p[q[3]],col)}}
function ell(x,y,z,a,b,c,col,n=18,m=12){function p(i,j){let u=i/n*Math.PI*2,v=j/m*Math.PI;return[x+a*Math.sin(v)*Math.cos(u),y+b*Math.cos(v),z+c*Math.sin(v)*Math.sin(u)]}for(let j=0;j<m;j++)for(let i=0;i<n;i++){tri(p(i,j),p(i+1,j),p(i+1,j+1),col);tri(p(i,j),p(i+1,j+1),p(i,j+1),col)}}
function limb(a,b,r,col){let d=b.map((v,i)=>v-a[i]),l=Math.hypot(...d),u=Math.abs(d[1]/l)>.9?[1,0,0]:[0,1,0];let v=[d[1]*u[2]-d[2]*u[1],d[2]*u[0]-d[0]*u[2],d[0]*u[1]-d[1]*u[0]],vl=Math.hypot(...v);v=v.map(x=>x/vl*r);let w=[d[1]*v[2]-d[2]*v[1],d[2]*v[0]-d[0]*v[2],d[0]*v[1]-d[1]*v[0]].map(x=>x/l);function p(c,i){let t=i/10*Math.PI*2;return c.map((x,j)=>x+v[j]*Math.cos(t)+w[j]*Math.sin(t))}for(let i=0;i<10;i++){tri(p(a,i),p(b,i),p(b,i+1),col);tri(p(a,i),p(b,i+1),p(a,i+1),col)}ell(...b,r,r,r,col,10,6)}
function person(x,z,t,talk,female=false,wife=false){let bob=talk?Math.sin(t*8)*.013:0, y=bob;let shirt=female?[188,67,101]:[223,159,40];if(wife)shirt=[111,85,156];
 for(let s of [-1,1]){limb([x+s*.21,.77,z],[x+s*.23,.29,z+.18],.16,dark);ell(x+s*.23,.19,z+.29,.19,.12,.32,[36,34,39]);}
 ell(x,1.09+y,z,.55,.62,.32,shirt); if(female)ell(x,1.86+y,z-.07,.39,.46,.3,hair);
 ell(x,1.87+y,z,.33,.39,.29,skin);ell(x,1.68+y,z+.14,.29,.17,.21,skin);
 // Ears, broad nose, separate white eyeballs and pupils.
 for(let s of [-1,1]){ell(x+s*.33,1.86+y,z,.073,.11,.065,skin,10,6);ell(x+s*.135,1.96+y,z+.258,.115,.115,.059,[251,248,237],12,8);let blink=(t%3.9)>3.78;if(blink)box(x+s*.135,1.96+y,z+.313,.17,.018,.015,hair);else ell(x+s*.135+.015,1.955+y,z+.314,.037,.05,.025,dark,10,6);box(x+s*.135,2.105+y+Math.sin(t*3)*.01,z+.28,.18,.035,.035,hair)}
 ell(x,1.84+y,z+.32,.10,.085,.13,skin,12,8);
 ell(x,1.70+y,z+.325,.125,talk?.024+Math.abs(Math.sin(t*20))*.062:.013,.025,[72,35,33],12,8);
 if(talk)box(x,1.727+y,z+.348,.14,.022,.015,[255,247,222]);
 if(!female){for(let i=0;i<5;i++)ell(x-.2+i*.085,2.20+y,z-.05,.095,.085,.15,hair,10,6);}
 // Phone held at ear; free hand gestures on speech beats.
 if(!wife){limb([x-.43,1.36,z],[x-.66,1.15,z+.08],.11,shirt);limb([x-.66,1.15,z+.08],[x-.38,1.90,z+.12],.085,skin);box(x-.39,1.94,z+.16,.12,.29,.09,dark);}
 let g=talk?Math.sin(t*5)*.14:0;limb([x+.43,1.37,z],[x+.68,1.02+g,z+.15],.105,shirt);limb([x+.68,1.02+g,z+.15],[x+.83,1.05+g*2,z+.37],.08,skin);ell(x+.83,1.05+g*2,z+.37,.12,.075,.11,skin,10,6);
}
function home(t,talk){box(0,-.15,0,14,.25,14,[164,119,82]);box(0,2.3,-1.55,14,4.8,.15,[223,207,165]);for(let i=-5;i<6;i++)box(i,.01,0,.018,.01,9,[133,93,67]);
 // Window with slatted Spanish roller blind and distant buildings.
 box(-2.6,2.25,-1.42,1.7,1.65,.12,[244,235,208]);box(-2.6,2.25,-1.32,1.5,1.46,.06,[114,181,205]);for(let i=0;i<9;i++)box(-2.6,2.94-i*.075,-1.25,1.52,.055,.04,[197,177,143]);box(-2.6,2.2,-1.20,.06,1.5,.07,[240,232,206]);
 // Sofa: rounded cushions rather than cubes.
 box(0,.43,-.45,3.8,.65,1.2,[52,115,106]);ell(0,.94,-.92,1.85,.56,.23,[63,132,121]);for(let x of [-1.18,0,1.18])ell(x,.79,-.35,.58,.17,.53,[76,146,131]);for(let x of [-1.9,1.9])ell(x,.87,-.4,.22,.39,.65,[49,111,104]);
 box(2.75,1.12,-1.36,1.15,.13,.24,[98,65,44]);ell(2.72,1.54,-1.32,.25,.39,.08,[45,112,74]);
 person(-.7,0,t,talk);person(1.0,-.05,t,false,true,true);
 // Coffee table, remote, olives and bread.
 box(-.35,.37,1.23,2.7,.12,.7,[127,75,46]);box(.15,.46,1.12,.35,.06,.12,dark);ell(-.6,.46,1.2,.25,.045,.18,[236,227,200]);for(let i=0;i<6;i++)ell(-.75+i*.05,.51,1.2,.04,.035,.035,[85,103,37],8,5);
}
function gym(t,talk){box(0,-.1,0,14,.2,12,[59,66,76]);box(0,2.3,-2,14,4.8,.12,[199,220,211]);box(0,2.5,-1.89,3.9,.8,.05,[35,68,74]);
 for(let x of [-3.3,3.3]){box(x,1.3,-1.8,1.6,2.2,.08,[107,160,170]);for(let j=0;j<3;j++){let xx=x-.5+j*.5;box(xx,.7,-.9,.32,.14,1,dark);limb([xx,.7,-.9],[xx,1.4,-1.1],.04,dark)}}
 person(0,0,t,talk,true);box(0,.63,.58,3.6,1.2,.7,[43,105,114]);box(0,1.28,.58,3.8,.12,.85,[222,177,91]);box(.85,1.62,.35,.7,.5,.10,dark);limb([.85,1.3,.35],[.85,1.5,.35],.05,dark);box(-1.15,1.38,.6,.4,.07,.3,[241,240,224]);
}
function frame(n){let t=n/FPS,c=plan.clips.find(c=>t>=c.t&&t<c.end),idx=plan.clips.findIndex(c=>t<c.end);if(idx<0)idx=6;let female=idx%2===1;tris=[];if(female)gym(t,!!c);else home(t,!!c);
 const R=new Render(W,H);R.sun=[-.35,.8,.48];R.fogMax=0;R.gradBg([225,217,196],[225,217,196],[225,217,196]);let eye,center;
 if(female){eye=[1.1,2.05,4.7];center=[0,1.65,0];}else if(idx===6){let q=Math.min(1,(t-25.6)/3);eye=[.25,2.18,5.5+q];center=[.15,1.35,0];}else if(idx===2||idx===4){eye=[.2,2.08,3.8];center=[-.65,1.70,0];}else{eye=[2.35,2.5,6.1];center=[-.1,1.22,0];}
 R.cam(eye,center,.72);R.mesh(tris);const C=new Canvas(W,H);R.blitInto(C,0);C.savePNG(O+'/frames/f'+String(n).padStart(5,'0')+'.png');}
fs.mkdirSync(O+'/frames',{recursive:true});if(process.argv.includes('--preview')){for(let n of [40,170,265,370,510,660])frame(n);}else{for(let n=0;n<plan.duration*FPS;n++){frame(n);if(n%120===0)console.log(n)}}
