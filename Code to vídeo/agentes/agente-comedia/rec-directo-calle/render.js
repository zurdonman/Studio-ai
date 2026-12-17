'use strict';
const fs=require('fs'),path=require('path');
const helpers=fs.readFileSync(path.join(__dirname,'../rec-reconstruido/render.js'),'utf8').split('const SHOTS=')[0].replace("process.env.REC_OUT||'video/out/rec-reconstruido'","process.env.REC_OUT||'video/out/rec-directo-calle'").replace('FPS=24,D=72','FPS=24,D=150');
new Function('require','__dirname','process',helpers+'\n'+fs.readFileSync(path.join(__dirname,'runtime.js'),'utf8'))(require,__dirname,process);
