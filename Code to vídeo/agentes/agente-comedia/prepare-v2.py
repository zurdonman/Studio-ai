import wave,json,subprocess,pathlib,numpy as np,imageio_ffmpeg
out=pathlib.Path('video/out/baja-v2'); ff=imageio_ffmpeg.get_ffmpeg_exe(); lines=['Hola. Quería darme de baja. Llevo ocho meses pagando y no he venido nunca.','Para darse de baja tiene que venir en persona.','¡Si precisamente me apunto porque creo que voy a venir!','Podemos ofrecerle la tarifa sofá. No viene, pero le mandamos una toalla.','¿Y cuánto cuesta?','Diez euros más. Pero pone deportista en la aplicación.','Ponme dos. Mi mujer tampoco viene.']
clips=[]; cursor=.35
for i,text in enumerate(lines):
 p=out/f'{i+1:02}.wav'; raw=subprocess.check_output([ff,'-v','error','-i',str(p),'-f','f32le','-ar','48000','-ac','1','-']); a=np.frombuffer(raw,dtype='<f4').copy(); clips.append(dict(t=cursor,end=cursor+len(a)/48000,text=text,speaker=i%2,data=a)); cursor+=len(a)/48000+(.32 if i!=5 else .55)
dur=max(30,cursor+.8); audio=np.zeros(int(dur*48000),np.float32)
for c in clips:
 start=round(c['t']*48000); audio[start:start+len(c['data'])]+=c.pop('data')*.86
# Subtle room tone; original two-note comic sting after punchline.
rng=np.random.default_rng(12); audio+=rng.normal(0,.0005,len(audio))
for at,f in [(cursor,196),(cursor+.16,146.83),(cursor+.33,98)]:
 t=np.arange(int(.26*48000))/48000; a=.09*np.sin(2*np.pi*f*t)*np.exp(-t*17); k=int(at*48000)
 if k+len(a)<len(audio):audio[k:k+len(a)]+=a
with wave.open(str(out/'mix.wav'),'wb') as w:w.setparams((1,2,48000,0,'NONE',''));w.writeframes((np.clip(audio,-1,1)*32767).astype('<i2').tobytes())
(out/'timeline.json').write_text(json.dumps(dict(duration=dur,clips=clips),ensure_ascii=False)); print('Duration',dur, 'timeline',[(round(c['t'],2),round(c['end'],2)) for c in clips])
r=[float(np.sqrt(np.mean(audio[i:i+2000]**2))) for i in range(0,len(audio),2000)]
(out/'mouth.json').write_text(json.dumps(r))
