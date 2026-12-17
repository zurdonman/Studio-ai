from pathlib import Path
import ast,json,subprocess,wave
import numpy as np
import imageio_ffmpeg
O=Path('video/out/rec-culto-ventana');B=Path('video/out/rec-directo-calle');D=267;SR=48000;ff=imageio_ffmpeg.get_ffmpeg_exe();rng=np.random.default_rng(410)
old=json.loads((B/'timeline.json').read_text())['clips']
new=[('entrada',36,'Dani','Ya estamos dentro, Adrián. ¿Seguís viendo el directo? Dejad un comentario si se oye bien. La puerta sigue detrás, tenemos la salida localizada. Vamos a mirar la escalera. Tú quédate cerca y alumbra donde piso.'),('susto',71.2,'Dani','¡Ah! ¡Adrián, corre! ¡Corre, corre, por aquí! ¡No te pares, lo tenemos detrás! ¡Baja, baja! ¡No mires atrás!'),('barrotes',99.2,'Dani','Estos barrotes están en la parte de dentro. Mira las uniones con el marco, parecen soldadas. No los vamos a poder quitar. Busca otra salida, Adrián. Yo vigilo la escalera. Vamos juntos, no te quedes atrás.'),('reaccion',114.5,'Adrián','¡Lo he visto! ¡Sigue grabando, sigue grabando! No, no vuelvas a enfocar ahí. ¡Muévete! ¿Sigues conmigo? Te veo. Estoy detrás de ti. No te separes.'),('culto',150,'Adrián','Dani, espera. La puerta se está abriendo. Veo un salón, con un altar al fondo. Hay varias personas rezando. Ahora se han girado todas a la vez. Tienen los ojos rojos. ¡Vámonos, Dani! ¡Por la izquierda!'),('huida',173,'Dani','¡Por la izquierda! ¡Esa puerta, la primera! ¡Sube, sube, yo voy detrás! ¡No sueltes la cámara! Hay una habitación arriba. ¡Entra! ¡Cierra la puerta, rápido! ¿Oyes los pasos? Vienen por la escalera.'),('armario',199,'Adrián','Ese armario, está justo al lado. Ayúdame a empujarlo contra la puerta. A la de tres. Una, dos, ¡tres! Un poco más. ¡Empuja! Vale, está atravesado. Eso los frenará, pero no va a aguantar mucho. Mira, por aquí hay un pasillo con más puertas.'),('pasillo',222.5,'Adrián','No abras esas puertas. Primero vamos hasta el fondo del pasillo. Veo luz, puede que haya una ventana. ¡Aquí, Dani! Acércate y mira si da a la calle. Oigo golpes en la habitación de atrás. El armario está aguantando.'),('ventana',240.5,'Dani','¡Una ventana! Ven, Adrián, por aquí. Para un momento. No veo bien lo que hay abajo. Gente, esto va para vosotros, los que seguís en el directo. ¿Qué hacemos? ¿Saltamos por la ventana y salimos de aquí, o intentamos buscar un arma? Decidlo en los comentarios. ¡Rápido, están golpeando la puerta!')]
clips=[(str(c['id']),c['t'],c['speaker'],c['text']) for c in old if str(c['id']) not in ['02','06','07']]+new;clips.sort(key=lambda c:c[1])
mix=np.zeros((D*SR,2),np.float32);mouth=np.zeros(D*24);P=[]
def place(a,t,gain=1,pan=0):
 k=round(t*SR);a=a[:len(mix)-k];mix[k:k+len(a),0]+=a*gain*np.sqrt((1-pan)/2);mix[k:k+len(a),1]+=a*gain*np.sqrt((1+pan)/2)
for i,t,s,text in clips:
 f=O/f'{i}.wav';f=f if f.exists() else B/f'{i}.wav';a=np.frombuffer(subprocess.check_output([ff,'-v','error','-i',str(f),'-f','f32le','-ac','1','-ar',str(SR),'-']),dtype='<f4').copy();place(a,t,.9,-.18 if s=='Dani' else .12);end=t+len(a)/SR;P.append(dict(id=i,t=t,end=end,speaker=s,text=text))
 if s=='Dani':
  for n in range(round(t*24),min(len(mouth),round(end*24))):
   off=max(0,round((n/24-t)*SR));c=a[off:off+2000]
   if len(c):mouth[n]=min(1,float(np.sqrt(np.mean(c*c)))*11)
assert all(a['end']<=b['t'] for a,b in zip(P,P[1:])),[(a['id'],b['id']) for a,b in zip(P,P[1:]) if a['end']>b['t']]
# Fresh deterministic ambience and effects; no obsolete 'closed from outside' voice in this mix.
x=np.arange(D*SR,dtype=np.float32)/SR;place(.0018*np.sin(2*np.pi*49*x)+rng.normal(0,.0009,len(x)).astype(np.float32),0)
for start,end,step in [(32,36,.43),(38,58,.46),(73,97,.30),(114,146,.34),(173,195,.25),(222,240,.27)]:
 for j,t in enumerate(np.arange(start,end,step)):
  v=np.arange(round(.18*SR))/SR;a=(np.sin(v*2*np.pi*98)+rng.normal(0,.1,len(v)))*np.exp(-v*35);place(a,t,.065,(-1 if j%2 else 1)*.4);place(a,t+.12,.03,.3)
for t in [71.4,122.3,166.5,198.7,232,237,258,262,264]:
 v=np.arange(round(.65*SR))/SR;a=(np.sin(v*2*np.pi*64)+rng.normal(0,.14,len(v)))*np.exp(-v*16);place(a,t,.16)
for t,dur in [(149,4),(200,3),(204,15)]:
 v=np.arange(round(dur*SR))/SR;a=np.convolve(rng.normal(0,1,len(v)),np.ones(21)/21,mode='same')*np.sin(np.pi*v/dur);place(a,t,.045)
# Six low murmuring resonances, no intelligible replacement for dialogue.
for k in range(6):
 v=np.arange(19*SR)/SR;a=np.sin(v*2*np.pi*(82+k*9))*(.6+.4*np.sin(v*(1.8+k*.17)))*np.sin(np.pi*v/19);place(a,150,.003,(-1 if k%2 else 1)*.5)
peak=float(np.max(np.abs(mix)));mix*=min(1,.88/max(.01,peak));mix[-SR:]*=np.linspace(1,0,SR)[:,None]
with wave.open(str(O/'mix.wav'),'wb') as w:w.setparams((2,2,SR,0,'NONE','not compressed'));w.writeframes((mix*32767).astype('<i2').tobytes())
(O/'mouth.json').write_text(json.dumps(mouth.tolist()));(O/'timeline.json').write_text(json.dumps(dict(duration=D,clips=P,peak=float(np.max(np.abs(mix)))),ensure_ascii=False,indent=2));print('Dialogue',sum(c['end']-c['t'] for c in P),'seconds; peak',float(np.max(np.abs(mix))))
