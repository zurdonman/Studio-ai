from pathlib import Path
import subprocess,wave,json
import numpy as np
import imageio_ffmpeg
O=Path('video/out/rec-directo-calle');SR=48000;D=150;ff=imageio_ffmpeg.get_ffmpeg_exe();rng=np.random.default_rng(9181);mix=np.zeros((SR*D,2),np.float32)
clips=[('intro-01', 0.6, 'Dani', '¡Buenas, gente! Hoy toca capítulo paranormal. Esta es la casa que nos habéis recomendado en los comentarios. Decís que está muy guay. Adrián, ¿se está viendo bien?'), ('intro-02', 13.4, 'Adrián', 'Se ve perfectamente. Pero yo grababa el vídeo de día. ¿Seguro que quieres entrar ahora?'), ('intro-03', 21, 'Dani', 'Mira qué valiente el cámara. Si aparece algo, tú no cortes el directo. Venga, vamos a comprobar qué tiene esta casa tan especial.'), ('02', 43, 'Dani', 'Suena arriba. Voy delante, alumbra los peldaños. No toques la barandilla, está helada. Un momento. ¿Por qué hay huellas mojadas bajando hacia nosotros?'), ('03', 58, 'Adrián', 'Primer piso. El sonido viene de esa puerta. Dani, no te acerques. Se está abriendo sola. Yo no he tocado nada. ¿Quién hay dentro?'), ('05', 84.8, 'Adrián', 'Despacio en los escalones. Ya veo la salida. ¿Y esas barras? Antes no estaban. Dani, prueba el tirador. Voy a dejar la cámara encendida.'), ('06', 99.2, 'Dani', 'No se mueve. Está cerrada desde fuera. Espera, alguien está golpeando al otro lado. No respondas. Tenemos que buscar otro camino. Por aquí abajo no salimos.'), ('07', 114.5, 'Adrián', 'Volvemos a subir, pero juntos. En el plano del portal había otra escalera en el segundo. Dani, no te adelantes. La luz de abajo acaba de apagarse.'), ('08', 128, 'Dani', 'Este tramo no estaba tan alto antes. Sigue mi linterna. Allí hay una puerta. ¿Has oído eso? Nos están llamando por nuestro nombre desde dentro.')]
def noise(sec):return rng.normal(0,1,round(sec*SR)).astype(np.float32)
def place(a,t,gain=1,pan=0):
 k=round(t*SR);a=a[:max(0,len(mix)-k)]
 if len(a):mix[k:k+len(a),0]+=a*gain*np.sqrt((1-pan)/2);mix[k:k+len(a),1]+=a*gain*np.sqrt((1+pan)/2)
def movie_time(t):return 36+t/2 if t<12 else t+30
def put(a,t,gain=1,pan=0):place(a,movie_time(t),gain,pan)
P=[];mouth=np.zeros(D*24)
for i,t,s,text in clips:
 a=np.frombuffer(subprocess.check_output([ff,'-v','error','-i',str(O/f'{i}.wav'),'-f','f32le','-ac','1','-ar',str(SR),'-']),dtype='<f4').copy();place(a,t,.91,-.20 if s=='Dani' else .10);place(a,t+.09,.038,.3);c={'id':i,'t':t,'end':t+len(a)/SR,'speaker':s,'text':text};P.append(c)
 if s=='Dani':
  for n in range(round(t*24),min(len(mouth),round(c['end']*24))):
   off=max(0,round((n/24-t)*SR));chunk=a[off:off+2000]
   if len(chunk):mouth[n]=min(1,float(np.sqrt(np.mean(chunk*chunk)))*11)
assert all(a['end']<=b['t'] for a,b in zip(P,P[1:]))
x=np.arange(D*SR,dtype=np.float32)/SR;place(noise(D)*.0009+.0018*np.sin(2*np.pi*49*x),0)
events=[]
for a,b,interval in [(1,12,.48),(12,16,.58),(16,28,.40),(28,44,.52),(48,52,.35),(52,61,.40),(61,64,.26),(80,88,.35),(88,96,.4),(96,112,.4),(112,116,.5)]:
 for j,t in enumerate(np.arange(a,b,interval)):
  v=np.arange(round(.21*SR))/SR;s=(np.sin(v*2*np.pi*93)+noise(.21)*.14)*np.exp(-v*35);put(s,float(t),.06,-.4 if j%2 else .3);put(s,float(t)+.11,.025,.6 if j%2 else -.5);events.append({'t':float(t),'kind':'steps'})
# Independent second walker, offset in time and stereo; muted during stationary shots.
for e in events.copy():
 if e['t']+.16<D:
  v=np.arange(round(.15*SR))/SR;put(np.sin(v*2*np.pi*114)*np.exp(-v*45),e['t']+.16,.027,.35)
for t in [10.8,12.1,14.1]:
 dur=.65;v=np.arange(round(dur*SR))/SR;put((np.sin(2*np.pi*760*v)+.5*np.sin(2*np.pi*940*v))*np.exp(-v*5)*(np.sin(v*2*np.pi*21)>.1),t,.018,-.4)
for t in [36.5,39.8,42.1,62.4,65.8,67.9,72.8,74.5,77.2,92.5,113.4,116.2,118.3]:
 v=np.arange(round(.55*SR))/SR;s=(np.sin(v*2*np.pi*(80-29*v))+noise(.55)*.18)*np.exp(-v*18);put(s,t,.13,0);put(s,t+.13,.032,.5);events.append({'t':t,'kind':'impact'})
for t,dur in [(35.5,2),(65.1,2.5),(75,1.2),(115.8,2.4)]:
 v=np.arange(round(dur*SR))/SR;put(np.convolve(noise(dur),np.ones(17)/17,mode='same')*np.sin(np.pi*v/dur)**.7,t,.055,-.15)
for t,dur in [(41.2,.8),(92.3,.9),(112.0,1.3)]:
 v=np.arange(round(dur*SR))/SR;s=(np.convolve(noise(dur),np.ones(27)/27,mode='same')+.08*np.sin(2*np.pi*67*v))*np.sin(np.pi*v/dur)**.6;put(s,t,.18,.4)
for t in [40.4,43.4,46,50.7,64.5,68.1,80.5,94.5,111.1,114.6,117.5]:
 dur=.5;v=np.arange(round(dur*SR))/SR;put(np.convolve(noise(dur),np.ones(7)/7,mode='same')*np.sin(np.pi*v/dur)**2,t,.031,.1)
# Cliffhanger remains inside: a metallic latch, pressure behind the door, then cut.
v=np.arange(round(1.0*SR))/SR;put((np.sin(2*np.pi*53*v)+noise(1)*.05)*np.sin(np.pi*v),118.6,.11)
for t in [32.2,32.65,33.1,33.55,34,34.45,34.9,35.35]:
 v=np.arange(round(.20*SR))/SR;place(np.sin(v*2*np.pi*110)*np.exp(-v*40),t,.05,-.25)
v=np.arange(round(.9*SR))/SR;place(np.convolve(noise(.9),np.ones(19)/19,mode='same')*np.sin(np.pi*v/.9),36.15,.05)
# Soft outdoor air, fading as both cross the threshold.
v=np.arange(round(36*SR))/SR;air=np.convolve(noise(36),np.ones(31)/31,mode='same')*.006;air*=1-np.clip((v-32)/4,0,1);place(air,0)
mix[149*SR:]*=np.linspace(1,0,SR,dtype=np.float32)[:,None];peak=float(abs(mix).max());mix*=min(1,.88/max(.01,peak))
with wave.open(str(O/'mix.wav'),'wb') as w:w.setparams((2,2,SR,0,'NONE','not compressed'));w.writeframes((np.clip(mix,-1,1)*32767).astype('<i2').tobytes())
(O/'timeline.json').write_text(json.dumps({'duration':D,'clips':P,'events':events,'peak':float(abs(mix).max())},ensure_ascii=False,indent=2));(O/'mouth.json').write_text(json.dumps(mouth.tolist()));print('Audio',D,'s; diálogo',sum(c['end']-c['t'] for c in P),'s; pico',float(abs(mix).max()))
