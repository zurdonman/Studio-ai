from pathlib import Path
import subprocess,wave,json
import numpy as np
import imageio_ffmpeg
O=Path('video/out/rec-reconstruido');SR=48000;D=72;ff=imageio_ffmpeg.get_ffmpeg_exe();rng=np.random.default_rng(7103);mix=np.zeros((SR*D,2),np.float32)
clips=[(1,.4,'Adrián','Dani, sigo grabando. La puerta del tercero estaba abierta. ¿Me oyes? Aquí no vive nadie desde el incendio. Hay un teléfono sonando al fondo.'),(2,12.9,'Dani','Adrián, escucha. No entres. Estoy viendo tu directo y hay alguien al final del pasillo. No es una sombra. Está mirando a la cámara. ¡Cierra esa puerta!'),(4,39,'Dani','No está al otro lado de la puerta. Mira el cristal. Despacio. No te des la vuelta. Corre al fondo, a la luz verde. ¡Ahora, Adrián, corre!'),(5,58,'Adrián','La salida está cerrada. No hay manilla por este lado. Dani. El directo acaba de terminar. ¿Por qué sigo oyendo tu voz aquí dentro?')]
def noise(sec):return rng.normal(0,1,round(sec*SR)).astype(np.float32)
def put(a,t,gain=1,pan=0):
 k=round(t*SR);a=a[:max(0,len(mix)-k)]
 if not len(a):return
 mix[k:k+len(a),0]+=a*gain*np.sqrt((1-pan)/2);mix[k:k+len(a),1]+=a*gain*np.sqrt((1+pan)/2)
P=[]
for i,t,s,text in clips:
 a=np.frombuffer(subprocess.check_output([ff,'-v','error','-i',str(O/f'{i:02}.wav'),'-f','f32le','-ac','1','-ar',str(SR),'-']),dtype='<f4').copy()
 if s=='Dani':
  # Mild handset saturation, not a robotic voice replacement.
  a=np.tanh(a*1.25)/1.25
 put(a,t,.92,0 if s=='Adrián' else -.12);put(a,t+.085,.045,.35);P.append({'id':i,'t':t,'end':t+len(a)/SR,'speaker':s,'text':text})
x=np.arange(D*SR,dtype=np.float32)/SR;bed=noise(D)*.0009+.002*np.sin(x*2*np.pi*49);put(bed,0,.75)
# Air pressure / fluorescent hum, quiet enough under speech.
put(.002*np.sin(x*2*np.pi*98)+.0012*np.sin(x*2*np.pi*62.2),0)
events=[]
for a,b,interval in [(1,8,.49),(12,20,.47),(48,59,.29)]:
 for j,t in enumerate(np.arange(a,b,interval)):
  v=np.arange(round(.20*SR))/SR;s=(np.sin(v*2*np.pi*95)+noise(.2)*.12)*np.exp(-v*35);put(s,float(t),.072,-.35 if j%2 else .35);put(s,float(t)+.055,.016,.4 if j%2 else -.4);events.append({'t':float(t),'kind':'step'})
for t in [22.3,24.9,32.3,33.15,34.1,45.1,45.65,59.8,61.7,69.7]:
 v=np.arange(round(.55*SR))/SR;s=(np.sin(v*2*np.pi*(80-30*v))+noise(.55)*.25)*np.exp(-v*19);put(s,t,.18,0);put(s,t+.09,.035,.4);events.append({'t':t,'kind':'impact'})
for t in [8.1,9.8,11.2]:
 v=np.arange(round(.65*SR))/SR;s=(np.sin(2*np.pi*780*v)+.6*np.sin(2*np.pi*940*v))*np.exp(-v*5)*(np.sin(v*2*np.pi*21)>.1);put(s,t,.020,-.7)
for t,dur in [(20,2.3),(28,4),(45,1.4)]:
 v=np.arange(round(dur*SR))/SR;s=np.convolve(noise(dur),np.ones(19)/19,mode='same')*np.sin(np.pi*v/dur)**.7;put(s,t,.09,-.2);events.append({'t':t,'kind':'scrape'})
for t,dur in [(17.5,.6),(41.7,.6),(45.6,.7),(65.4,.5),(68.7,1.1)]:
 v=np.arange(round(dur*SR))/SR;s=(np.convolve(noise(dur),np.ones(29)/29,mode='same')+.14*np.sin(2*np.pi*67*v))*np.sin(np.pi*v/dur)**.6;put(s,t,.20,.5);events.append({'t':t,'kind':'creature'})
for t in [27,30,35.7,37.2,47.2,50,53,55.5,57,63,66.8]:
 v=np.arange(round(.55*SR))/SR;s=np.convolve(noise(.55),np.ones(7)/7,mode='same')*np.sin(np.pi*v/.55)**2;put(s,t,.035)
# Closing interference and sudden loss, not repeated flashing.
v=np.arange(round(.25*SR))/SR;put(noise(.25)*np.exp(-v*15),69.75,.10)
mix[70*SR:]*=np.linspace(1,0,2*SR,dtype=np.float32)[:,None];peak=float(abs(mix).max());mix*=min(1,.88/max(.01,peak))
with wave.open(str(O/'mix.wav'),'wb') as w:w.setparams((2,2,SR,0,'NONE','not compressed'));w.writeframes((np.clip(mix,-1,1)*32767).astype('<i2').tobytes())
(O/'timeline.json').write_text(json.dumps({'duration':D,'clips':P,'events':events,'peak':float(abs(mix).max())},ensure_ascii=False,indent=2));print('Audio:',D,'s; diálogo:',sum(c['end']-c['t'] for c in P),'s; pico:',float(abs(mix).max()))
