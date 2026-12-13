'use strict';
// Original procedural sitcom. Reuses the repository's CPU near-plane rasterizer.
const fs=require('fs'),path=require('path');
const {Render,Canvas}=require('../../motor-escenarios-ab/lib-clipping');
const O=path.resolve('video/out/baja-v2'), plan=JSON.parse(fs.readFileSync(O+'/timeline.json'));
const W=854,H=480,FPS=24;let tris=[],mouth=0;const envelope=JSON.parse(fs.readFileSync(O+'/mouth.json'));
const skin=[237,173,125],hair=[66,39,29],blue=[40,111,153],dark=[28,35,48];
function tri(a,b,c,col){tris.push(...a,...b,...c,...col)}
function box(x,y,z,a,b,c,col){let p=[];for(let k=0;k<8;k++)p.push([x+((k&1)?a:-a)/2,y+((k&2)?b:-b)/2,z+((k&4)?c:-c)/2]);for(const q of [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]){tri(p[q[0]],p[q[1]],p[q[2]],col);tri(p[q[0]],p[q[2]],p[q[3]],col)}}
function ell(x,y,z,a,b,c,col,n=28,m=18){function p(i,j){let u=i/n*Math.PI*2,v=j/m*Math.PI;return[x+a*Math.sin(v)*Math.cos(u),y+b*Math.cos(v),z+c*Math.sin(v)*Math.sin(u)]}for(let j=0;j<m;j++)for(let i=0;i<n;i++){tri(p(i,j),p(i+1,j),p(i+1,j+1),col);tri(p(i,j),p(i+1,j+1),p(i,j+1),col)}}
function limb(a,b,r,col){let d=b.map((v,i)=>v-a[i]),l=Math.hypot(...d),u=Math.abs(d[1]/l)>.9?[1,0,0]:[0,1,0];let v=[d[1]*u[2]-d[2]*u[1],d[2]*u[0]-d[0]*u[2],d[0]*u[1]-d[1]*u[0]],vl=Math.hypot(...v);v=v.map(x=>x/vl*r);let w=[d[1]*v[2]-d[2]*v[1],d[2]*v[0]-d[0]*v[2],d[0]*v[1]-d[1]*v[0]].map(x=>x/l);function p(c,i){let t=i/10*Math.PI*2;return c.map((x,j)=>x+v[j]*Math.cos(t)+w[j]*Math.sin(t))}for(let i=0;i<10;i++){tri(p(a,i),p(b,i),p(b,i+1),col);tri(p(a,i),p(b,i+1),p(a,i+1),col)}ell(...b,r,r,r,col,10,6)}
function person(x,z,t,talk,female=false,wife=false){let bob=talk?Math.sin(t*8)*.013:0, y=bob;let shirt=female?[188,67,101]:[223,159,40];if(wife)shirt=[111,85,156];
 for(let s of [-1,1]){limb([x+s*.21,.77,z],[x+s*.23,.29,z+.18],.16,dark);ell(x+s*.23,.19,z+.29,.19,.12,.32,[36,34,39]);}
 ell(x,1.09+y,z,.49,.50,.31,shirt);
 // Polo collar, seams, buttons and breast pocket.
 for(let side of [-1,1]){limb([x,1.53+y,z+.28],[x+side*.16,1.37+y,z+.30],.027,[245,217,166]);}
 for(let j=0;j<3;j++)ell(x,1.37-j*.09+y,z+.316,.022,.022,.012,dark,8,6);
 box(x+.24,1.24+y,z+.294,.15,.12,.022,shirt.map(v=>v*.81));
 for(let side of [-1,1]){box(x+side*.23,.23,z+.52,.21,.035,.015,[235,227,205]);for(let j=0;j<3;j++)box(x+side*.23,.28+j*.04,z+.38-j*.015,.16,.018,.02,[234,228,209]);}
 let headStart=tris.length;
 if(female)ell(x,1.86+y,z-.07,.39,.46,.3,hair);
 ell(x,1.87+y,z,.33,.39,.29,skin);ell(x,1.68+y,z+.14,.29,.17,.21,skin);
 // Ears, broad nose, separate white eyeballs and pupils.
 for(let s of [-1,1]){ell(x+s*.33,1.86+y,z,.073,.11,.065,skin,10,6);ell(x+s*.135,1.96+y,z+.258,.115,.115,.059,[251,248,237],12,8);let blink=((t+(wife?.7:0))%3.9)>3.78;if(blink)box(x+s*.135,1.96+y,z+.313,.17,.018,.015,hair);else ell(x+s*.135+(wife&&t>23.7?-.035:(!female&&t>26.5?.040:.015)),1.955+y,z+.314,.037,.05,.025,dark,10,6);limb([x+s*.135-.09,2.105+y+(wife&&t>26.4?-s*.045:0),z+.28],[x+s*.135+.09,2.105+y+(wife&&t>26.4?s*.045:0),z+.28],.018,hair)}
 ell(x,1.84+y,z+.32,.10,.085,.13,skin,12,8);
 ell(x,1.70+y,z+.325,.125,talk?.014+mouth*.09:.013,.025,[72,35,33],12,8);
 if(talk)box(x,1.727+y,z+.348,.14,.022,.015,[255,247,222]);
 if(!female){for(let i=0;i<6;i++)ell(x-.23+i*.085,2.20+y,z-.05,.10,.065,.16,hair,16,10);
 // Stubble stipples and nasolabial dimples.
 for(let i=0;i<17;i++){let u=i/16*Math.PI;ell(x+Math.cos(u)*.23,1.68+y-Math.sin(u)*.07,z+.29,.012,.018,.012,[117,79,56],6,4);}}
 else {for(let side of [-1,1]){ell(x+side*.34,1.73+y,z+.02,.044,.06,.044,[221,173,53],10,8);for(let j=0;j<3;j++)limb([x+side*.20,2.02+y,z+.28],[x+side*(.22+j*.018),2.06+y+j*.018,z+.27],.009,dark);}}
 // Enlarged head including all face parts, with a restrained reaction tilt.
 const tilt=wife&&t>plan.clips[6].t?-.10*Math.min(1,t-plan.clips[6].t):Math.sin(t*2)*.018;
 for(let k=headStart;k<tris.length;k+=12)for(let v=0;v<9;v+=3){let dx=(tris[k+v]-x)*1.58,dy=(tris[k+v+1]-(1.57+y))*1.52;tris[k+v]=x+dx*Math.cos(tilt)-dy*Math.sin(tilt);tris[k+v+1]=1.57+y+dx*Math.sin(tilt)+dy*Math.cos(tilt);tris[k+v+2]=z+(tris[k+v+2]-z)*1.48;}

 if(wife&&t<=26.5){limb([x-.43,1.37,z],[x-.60,1.03,z+.12],.10,shirt);limb([x-.60,1.03,z+.12],[x-.62,.96,z+.34],.075,skin);}
 // Phone held at ear; free hand gestures on speech beats.
 if(!wife){limb([x-.43,1.36,z],[x-.66,1.15,z+.08],.11,shirt);limb([x-.66,1.15,z+.08],[x-.57,2.12,z+.12],.085,skin);box(x-.57,2.13,z+.16,.14,.34,.095,dark);box(x-.57,2.13,z+.212,.10,.26,.015,[79,132,142]);for(let i=0;i<3;i++)ell(x-.62+i*.045,2.02,z+.23,.025,.07,.026,skin,10,6);}
 if(wife&&t>26.5){let f=Math.min(1,(t-26.5)/.5);for(let side of [-1,1]){limb([x+side*.43,1.37,z],[x+side*.48,1.03,z+.22],.10,shirt);limb([x+side*.48,1.03,z+.22],[x-side*.20*f,1.13,z+.41],.075,skin);}return;}
 let g=talk?Math.sin(t*5)*.14:0;limb([x+.43,1.37,z],[x+.68,1.02+g,z+.15],.105,shirt);limb([x+.68,1.02+g,z+.15],[x+.83,1.05+g*2,z+.37],.08,skin);ell(x+.83,1.05+g*2,z+.37,.12,.075,.11,skin,10,6);
 for(let i=0;i<4;i++)limb([x+.78+i*.032,1.05+g*2,z+.40],[x+.78+i*.032,1.05+g*2,z+.49],.018,skin);
}
function pot(x,y,z,r=.18){ell(x,y,z,r,r*.8,r,[175,88,58],18,10);ell(x,y+r*.6,z,r*.85,.025,r*.85,[63,47,35]);for(let j=0;j<7;j++){let a=j*2.4;let tip=[x+Math.cos(a)*r*1.7,y+r*(2+j*.14),z+Math.sin(a)*r];limb([x,y,z],tip,.016,[60,104,52]);ell(...tip,r*.38,r*.85,r*.22,[65+j*3,120+j*3,58],12,8);}}
function books(x,y,z,n=6){for(let j=0;j<n;j++){let h=.26+(j%3)*.08,c=[[171,75,52],[47,99,120],[205,158,60],[92,115,78]][j%4];box(x+j*.095,y+h/2,z,.075,h,.23,c);box(x+j*.095,y+h*.8,z+.12,.055,.015,.008,[227,211,171]);}}
function picture(x,y,z,w,h){box(x,y,z,w,h,.09,[101,63,40]);box(x,y,z+.055,w-.09,h-.09,.025,[238,220,180]);ell(x-w*.13,y+h*.1,z+.08,w*.12,h*.15,.01,[203,133,60],14,8);box(x,y-h*.22,z+.085,w*.75,h*.12,.01,[106,135,108]);}
function homeDetails(t){
 // Wall trims, radiator, sockets and curtain rail.
 box(0,.17,-1.41,14,.20,.07,[239,225,195]);box(0,3.65,-1.40,14,.1,.1,[244,231,203]);
 box(-2.6,.62,-1.27,1.25,.67,.16,[221,215,190]);for(let j=0;j<12;j++)box(-3.15+j*.1,.62,-1.16,.035,.57,.05,[188,185,167]);
 limb([-3.65,3.21,-1.14],[-1.55,3.21,-1.14],.035,[100,71,45]);for(let side of [-1,1])for(let j=0;j<5;j++)ell(-2.6+side*(.77+j*.055),2.38,-1.10,.045,.79,.06,[181+j*3,108+j*2,72]);
 picture(.1,3.03,-1.38,1.55,.56);picture(1.47,2.96,-1.38,.72,.72);
 // Clock, pendulum-free face with modelled indices and hands.
 ell(3.0,2.9,-1.32,.34,.34,.08,[99,66,42]);ell(3.0,2.9,-1.22,.29,.29,.025,[245,231,193]);for(let j=0;j<12;j++){let a=j*Math.PI/6;ell(3+Math.sin(a)*.245,2.9+Math.cos(a)*.245,-1.18,.014,.014,.008,dark,6,4);}limb([3,2.9,-1.15],[3.01,3.08,-1.15],.013,dark);limb([3,2.9,-1.15],[3.17,2.87,-1.15],.012,dark);
 // Bookcase with individual shelves, books and a little ceramic bull.
 box(-4.05,1.55,-.80,1.0,3.0,.45,[111,72,45]);for(let j=0;j<5;j++){let yy=.22+j*.59;box(-4.05,yy,-.48,1.02,.07,.69,[157,103,61]);books(-4.43,yy+.04,-.45,7);}
 // Floor lamp: metal stem, pleated shade and warm bulb.
 ell(2.55,.08,-.25,.28,.06,.28,[105,82,54]);limb([2.55,.1,-.25],[2.55,2.33,-.25],.032,[163,128,66]);ell(2.55,2.40,-.25,.40,.28,.36,[242,200,118]);ell(2.55,2.18,-.25,.30,.035,.26,[255,231,164]);
 // Side table with succulent, framed photo and stacked magazines.
 box(3.25,.80,-.10,.85,.09,.70,[142,89,53]);for(let a of [-1,1])for(let b of [-1,1])box(3.25+a*.31,.4,-.1+b*.24,.06,.8,.06,[101,65,41]);pot(3.3,1.0,-.12,.12);picture(3.0,1.04,.12,.23,.30);
 // Woven rug and tassels.
 box(0,.018,1.40,4.8,.018,2.1,[176,94,70]);for(let j=0;j<13;j++)box(-2.2+j*.36,.03,1.40,.018,.01,1.9,[218,177,121]);for(let j=0;j<5;j++)box(0,.032,.50+j*.45,4.6,.01,.018,[218,177,121]);
 // Table legs, terracotta coffee cups with handles, snack bowl and magazine.
 for(let a of [-1,1])for(let b of [-1,1])box(-.35+a*1.15,.18,1.23+b*.24,.065,.36,.065,[94,58,39]);
 for(let xx of [-1.12,.50]){ell(xx,.49,1.28,.115,.10,.115,[224,214,184]);ell(xx,.58,1.28,.088,.012,.088,[67,41,26]);for(let j=0;j<12;j++){let a=j*Math.PI/6;ell(xx+.13+Math.sin(a)*.046,.49+Math.cos(a)*.065,1.28,.018,.02,.018,[224,214,184],6,4);}}
 box(.65,.445,1.06,.40,.012,.30,[166,65,49]);box(.65,.453,1.06,.32,.006,.08,[239,219,164]);for(let j=0;j<4;j++)box(.65,.457,1.12+j*.025,.30,.005,.008,[238,219,180]);
 // Remote buttons and sofa piping/cushion seams.
 for(let j=0;j<6;j++)box(.03+j*.042,.5,1.12,.023,.015,.06,j===0?[183,64,49]:[142,148,141]);
 for(let xx of [-1.55,-.05,1.55])limb([xx,.85,-.82],[xx,1.30,-.91],.012,[112,166,143]);
}
function gymDetails(t){
 box(0,.15,-1.86,14,.16,.06,[67,89,88]);for(let xx=-6;xx<7;xx++)box(xx,.012,0,.025,.009,10,[85,95,100]);
 // Modelled dumbbell rack and plate weights.
 for(let z of [-1.10,-.50]){box(-2.65,.71,z,1.5,.08,.12,[129,144,150]);for(let xx of [-3.22,-2.10])limb([xx,.07,z],[xx,1.2,z],.045,[131,145,146]);}
 for(let j=0;j<5;j++){let xx=-3.20+j*.29;limb([xx-.10,.85,-.62],[xx+.10,.85,-.62],.025,[191,197,188]);for(let side of [-1,1])ell(xx+side*.09,.85,-.62,.045,.12,.12,[40,47,54],12,8);}
 // Exercise bicycle with wheels, pedals and handlebars.
 for(let xx of [2.45,3.45])ell(xx,.40,-.67,.065,.33,.33,[35,42,48],18,10);limb([2.45,.42,-.67],[3.12,.95,-.67],.045,[174,69,48]);limb([3.12,.95,-.67],[3.45,.42,-.67],.045,[174,69,48]);limb([2.45,.42,-.67],[3.45,.42,-.67],.035,[174,69,48]);limb([3.12,.85,-.67],[3.0,1.45,-.67],.035,[161,174,172]);box(3,1.49,-.67,.4,.08,.25,dark);limb([2.50,.6,-.67],[2.4,1.55,-.67],.035,[160,176,173]);limb([2.4,1.55,-.88],[2.4,1.55,-.44],.045,dark);
 // Wall clock and notice board, fire extinguisher and towel basket.
 ell(-2.0,3.12,-1.74,.25,.25,.055,[56,75,72]);ell(-2.0,3.12,-1.67,.215,.215,.015,[235,231,203]);limb([-2,3.12,-1.64],[-2,3.27,-1.64],.012,dark);limb([-2,3.12,-1.64],[-1.87,3.08,-1.64],.01,dark);
 box(2.1,2.72,-1.80,.95,.55,.06,[182,145,96]);for(let j=0;j<3;j++){box(1.82+j*.27,2.72,-1.75,.20,.35,.02,[238,226-j*8,190]);for(let k=0;k<4;k++)box(1.82+j*.27,2.80-k*.04,-1.73,.14,.008,.005,[111,128,117]);}
 ell(-1.95,.42,-1.4,.105,.29,.105,[181,48,35]);limb([-1.95,.71,-1.4],[-1.95,.79,-1.4],.03,dark);box(-1.95,.45,-1.29,.10,.17,.015,[236,220,183]);
 // Lockers: doors, ventilation slits, handles and number plates.
 for(let j=0;j<4;j++){let xx=4.2+j*.46;box(xx,1.16,-1.78,.44,2.2,.22,[85+j*8,124+j*4,128]);box(xx-.14,1.17,-1.64,.025,.18,.03,[212,214,195]);for(let k=0;k<4;k++)box(xx,1.96-k*.05,-1.65,.28,.012,.015,[46,75,78]);box(xx,1.64,-1.64,.12,.09,.02,[219,204,161]);}
 // Water dispenser, translucent-looking bottle and stacked cups.
 box(-4.25,.6,-.55,.51,1.15,.47,[219,225,218]);ell(-4.25,1.47,-.55,.20,.30,.20,[111,177,196]);box(-4.25,.91,-.29,.31,.24,.025,dark);ell(-4.1,1.24,-.35,.05,.065,.05,[245,240,214],10,6);
 // Counter slats, towels, membership cards, keyboard and bell.
 for(let j=0;j<17;j++)box(-1.65+j*.205,.63,.944,.034,1.05,.025,[69,128,131]);
 for(let j=0;j<3;j++){box(-1.16,1.36+j*.06,.55,.44,.05,.30,[239-j*13,223-j*10,181-j*7]);box(-1.16,1.37+j*.06,.71,.38,.015,.015,[196,163,120]);}
 box(.74,1.37,.75,.71,.025,.21,dark);for(let j=0;j<9;j++)for(let k=0;k<3;k++)box(.46+j*.065,1.39,.68+k*.06,.044,.011,.028,[147,164,157]);
 ell(-.51,1.40,.75,.12,.06,.12,[196,155,62]);ell(-.51,1.47,.75,.025,.025,.025,dark,10,6);pot(-1.55,1.44,.38,.095);
 box(.88,1.63,.413,.56,.36,.018,[75,121,132]);for(let j=0;j<4;j++)box(.88,1.74-j*.07,.426,.38,.016,.005,[178,211,187]);
}
function home(t,talk){homeDetails(t);box(0,-.15,0,14,.25,14,[164,119,82]);box(0,2.3,-1.55,14,4.8,.15,[223,207,165]);for(let i=-5;i<6;i++)box(i,.01,0,.018,.01,9,[133,93,67]);
 // Window with slatted Spanish roller blind and distant buildings.
 box(-2.6,2.25,-1.42,1.7,1.65,.12,[244,235,208]);box(-2.6,2.25,-1.32,1.5,1.46,.06,[114,181,205]);for(let i=0;i<9;i++)box(-2.6,2.94-i*.075,-1.25,1.52,.055,.04,[197,177,143]);box(-2.6,2.2,-1.20,.06,1.5,.07,[240,232,206]);
 // Sofa: rounded cushions rather than cubes.
 box(0,.43,-.45,3.8,.65,1.2,[52,115,106]);ell(0,.94,-.92,1.85,.56,.23,[63,132,121]);for(let x of [-1.18,0,1.18])ell(x,.79,-.35,.58,.17,.53,[76,146,131]);for(let x of [-1.9,1.9])ell(x,.87,-.4,.22,.39,.65,[49,111,104]);
 box(2.75,1.12,-1.36,1.15,.13,.24,[98,65,44]);pot(2.72,1.3,-1.22,.13);books(2.3,1.2,-1.2,3);
 person(-.7,0,t,talk);person(1.0,-.05,t,false,true,true);
 // Coffee table, remote, olives and bread.
 box(-.35,.37,1.23,2.7,.12,.7,[127,75,46]);box(.15,.46,1.12,.35,.06,.12,dark);ell(-.6,.46,1.2,.25,.045,.18,[236,227,200]);for(let i=0;i<6;i++)ell(-.75+i*.05,.51,1.2,.04,.035,.035,[85,103,37],8,5);
}
function gym(t,talk){gymDetails(t);box(0,-.1,0,14,.2,12,[59,66,76]);box(0,2.3,-2,14,4.8,.12,[199,220,211]);box(0,2.5,-1.89,3.9,.8,.05,[35,68,74]);
 for(let x of [-3.3,3.3]){box(x,1.8,-1.8,1.6,2.5,.08,[107,160,170]);for(let side of [-1,1])box(x+side*.83,1.8,-1.72,.045,2.55,.04,[188,199,192]);}

 person(0,0,t,talk,true);box(0,.63,.58,3.6,1.2,.7,[43,105,114]);box(0,1.28,.58,3.8,.12,.85,[222,177,91]);box(.85,1.62,.35,.7,.5,.10,dark);limb([.85,1.3,.35],[.85,1.5,.35],.05,dark);box(-1.15,1.38,.6,.4,.07,.3,[241,240,224]);
}
function frame(n){mouth=Math.min(1,(envelope[n]||0)*11);let t=n/FPS,c=plan.clips.find(c=>t>=c.t&&t<c.end),idx=plan.clips.findIndex(c=>t<c.end);if(idx<0)idx=6;let female=idx%2===1;tris=[];if(female)gym(t,!!c);else home(t,!!c);
 const R=new Render(W,H);R.sun=[-.35,.8,.48];R.fogMax=0;R.gradBg([225,217,196],[225,217,196],[225,217,196]);let eye,center;
 if(female){eye=[1.15,2.35,5.5];center=[0,1.70,0];}else if(idx===6){let q=Math.max(0,Math.min(1,(t-plan.clips[6].t)/4));eye=[.25,2.45,6.2+q*.5];center=[.15,1.48,0];}else if(idx===2||idx===4){eye=[.05,2.40,4.25];center=[-.65,1.92,0];}else{eye=[2.05,2.68,6.9];center=[-.1,1.43,0];}
 R.cam(eye,center,.72);R.mesh(tris);const C=new Canvas(W,H);R.blitInto(C,0);C.savePNG(O+'/frames/f'+String(n).padStart(5,'0')+'.png');}
fs.mkdirSync(O+'/frames',{recursive:true});if(process.argv.includes('--preview')){for(let n of [40,170,265,370,510,660])frame(n);}else{for(let n=0;n<plan.duration*FPS;n++){frame(n);if(n%120===0)console.log(n)}}
