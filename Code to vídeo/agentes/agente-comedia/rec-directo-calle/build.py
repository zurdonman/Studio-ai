from pathlib import Path
p=Path(__file__).parent
base=(p.parent/'rec-capitulo-abierto/runtime.js').read_text().split("if(process.argv.includes('--qa'))")[0]
assert 'function frameChapter' in base
base=base.replace("'video/out/rec-capitulo-abierto/mouth.json'","'video/out/rec-directo-calle/mouth.json'")
base=base.replace('function route(t){','function routeInside(t){').replace('function camera(t){','function cameraInside(t){')
# Performance changes are local to the new version, never edits to the old runtime.
old="if(!r.walk)yaw=t>=64&&t<80?Math.PI:t>=116?0:Math.atan2(R.eye[0]-r.x,R.eye[2]-r.z);"
assert old in base
base=base.replace(old,"const perf=acting(t,R);yaw=perf.bodyYaw;root[1]+=.003*Math.sin(G*2.2);")
base=base.replace("mouthEnvelope[Math.min(mouthEnvelope.length-1,Math.floor(t*24))]", "mouthEnvelope[Math.min(mouthEnvelope.length-1,Math.floor(G*24))]")
needle="if(name.startsWith('arm')){let side=name.endsWith('l')?-1:1,angle=r.walk?Math.sin(t*2*Math.PI/.62+side*Math.PI/2)*.28:0;if(t>=65&&t<79&&side===1)angle=-1.15; if(t>=115&&side===1)angle=-.95*(1-smooth((t-117)/.6));a=transformTrisPBR(a,{rx:angle,py:1.35});}"
assert needle in base
base=base.replace(needle,"if(/head|eye|pupil|hair|mouth/.test(name))a=transformTrisPBR(a,{ry:perf.headYaw,rx:perf.headPitch,py:1.53});\n  if(name.startsWith('arm'))a=shapeArm(a,name.endsWith('l')?-1:1,t,r);")
start=base.index("  if(name.startsWith('arm')){let side=",base.index('function companion'))
end=base.index('\n }\n // Two-bone',start)
base=base[:start]+"  if(name.startsWith('arm')){let side=name.endsWith('l')?-1:1,h=armPoint(side,t,r),save=T;T=[];ellipsoid(h,[.052,.065,.038],skin);if(side===-1){ellipsoid(add(h,[0,0,.075]),[.027,.028,.11],metal);ellipsoid(add(h,[0,0,.17]),[.026,.026,.012],lamp);}let hand=new Float32Array(T);T=save;R.meshPBR(transformTrisPBR(hand,{ry:yaw,tx:root[0],ty:root[1],tz:root[2]}),mats,{cullBack:false});}"+base[end:]
base=base.replace(' // Two-bone legs:', ' faceDetails(t,R,root,yaw,perf);\n // Two-bone legs:')
base=base.replace('(1+3*(mouthEnvelope', '(1+1.5*(mouthEnvelope')
# Swap only the entrance leaf; the exact interior layout remains.
start=base.index(' box(0,1.2,.05,3.6,2.4,.16,wood);')
end=base.index('\n if(t>=62)',start)
base=base[:start]+" entryLeaves();box(0,2.65,.12,.75,.2,.08,exit);"+base[end:]
base=base.replace("function frameChapter(n){let t=n/FPS", "function frameInterior(t,n){")
# The replacement above absorbs the old comma declaration correctly.
base=base.replace("function frameInterior(t,n){,R=", "function frameInterior(t,n){let R=")
base=base.replace("function frameInterior(t,n){,R", "function frameInterior(t,n){let R")
base=base.replace("function frameInterior(t,n){R=", "function frameInterior(t,n){let R=")
(p/'runtime.js').write_text(base+'\n'+(p/'acting-and-street.js').read_text())
print('Runtime construido:',p/'runtime.js')
