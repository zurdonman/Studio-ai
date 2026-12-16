'use strict';
// Reuse read-only geometry/rasterizer helpers; the approved short is never changed.
const fs=require('fs'),path=require('path');
const helpers=fs.readFileSync(path.join(__dirname,'../rec-reconstruido/render.js'),'utf8').split('const SHOTS=')[0].replace("process.env.REC_OUT||'video/out/rec-reconstruido'","process.env.REC_OUT||'video/out/rec-capitulo-abierto'").replace('FPS=24,D=72','FPS=24,D=120');
new Function('require','__dirname','process',helpers+'\n'+fs.readFileSync(path.join(__dirname,'runtime.js'),'utf8'))(require,__dirname,process);
