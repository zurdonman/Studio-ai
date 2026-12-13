from PIL import Image,ImageDraw,ImageFont
import pathlib,json,subprocess,imageio_ffmpeg,numpy as np,wave
O=pathlib.Path('video/out/baja-v2');p=json.loads((O/'timeline.json').read_text());ff=imageio_ffmpeg.get_ffmpeg_exe()
font=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',n)
F=font(28);small=font(16);logo=font(22)
# Phrase-level captions stay readable without covering the characters' faces.
phrases=[['Hola. Quería darme de baja.','Llevo ocho meses pagando','y no he venido nunca.'],['Para darse de baja','tiene que venir en persona.'],['¡Si precisamente me apunto','porque creo que voy a venir!'],['Podemos ofrecerle la tarifa sofá.','No viene,','pero le mandamos una toalla.'],['¿Y cuánto cuesta?'],['Diez euros más.','Pero pone DEPORTISTA','en la aplicación.'],['Ponme dos.','Mi mujer tampoco viene.']]
cmd=[ff,'-v','warning','-y','-f','rawvideo','-pix_fmt','rgb24','-s','854x480','-r','24','-i','-','-i',str(O/'mix.wav'),'-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','128k','-t','30','-movflags','+faststart',str(O/'La tarifa sofa - V2 cabezones.mp4')]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
for n in range(720):
 t=n/24;im=Image.open(O/'frames'/f'f{n:05}.png').convert('RGB');d=ImageDraw.Draw(im)
 idx=next((i for i,c in enumerate(p['clips']) if t<c['end']),6)
 if idx%2:
  d.text((554,141),'CUOTA',font=logo,anchor='mm',fill='#f9d47c',stroke_width=1,stroke_fill='#16343c')
  d.text((554,165),'FIT',font=font(20),anchor='mm',fill='#ebeee9')
 else:
  d.rounded_rectangle((20,18,194,48),radius=8,fill='#173b3b');d.text((107,33),'BARRIO ADENTRO',font=font(15),anchor='mm',fill='#f5deac')
 if t<2.7:
  d.text((427,67),'DARTE DE BAJA DEL GIMNASIO',font=font(22),anchor='mm',fill='#fff2cc',stroke_width=2,stroke_fill='#282c33')
 c=p['clips'][idx]
 if c['t']<=t<c['end']:
  parts=phrases[idx];weights=[len(s) for s in parts];position=(t-c['t'])/(c['end']-c['t'])*sum(weights);j=0
  while j<len(parts)-1 and position>weights[j]:position-=weights[j];j+=1
  text=parts[j];bounds=d.textbbox((0,0),text,font=F);w=bounds[2];d.rounded_rectangle(((854-w)/2-17,420,(854+w)/2+17,469),radius=8,fill='#18202a');d.text((427,445),text,font=F,anchor='mm',fill='#ffdb7b' if idx==6 else '#ffffff')
 if n in (40,170,265,370,510,660):im.save(O/f'preview-{n}.jpg')
 proc.stdin.write(im.tobytes())
proc.stdin.close();assert proc.wait()==0
# Decode whole output: encoding success alone is not sufficient.
subprocess.run([ff,'-v','error','-i',str(O/'La tarifa sofa - V2 cabezones.mp4'),'-f','null','-'],check=True)
with wave.open(str(O/'mix.wav')) as w:a=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')/32768;assert w.getnframes()/w.getframerate()==30
assert np.max(np.abs(a))<1
print('QA OK: 720 frames; 30 seconds; full MP4 decoded; audio peak',np.max(np.abs(a)), 'size', (O/'La tarifa sofa - V2 cabezones.mp4').stat().st_size)
