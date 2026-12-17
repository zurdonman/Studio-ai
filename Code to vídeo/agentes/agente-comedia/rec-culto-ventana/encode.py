from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageEnhance
import json,subprocess,sys,hashlib,re
import imageio_ffmpeg
O=Path('video/out/rec-culto-ventana');draft='--draft' in sys.argv;frames=O/('draft/frames' if draft else 'frames');W,H=(360,640) if draft else (720,1280);N=6408;P=json.loads((O/'timeline.json').read_text());F=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',max(9,round(n*W/720)));font=F(28);small=F(18)
subs=[]
for c in P['clips']:
 sentences=re.split(r'(?<=[.!?])\s+',c['text']);groups=[]
 for s in sentences:
  lines=[];line=''
  for word in s.split():
   q=(line+' '+word).strip()
   if font.getlength(q)>W*.88:lines.append(line);line=word
   else:line=q
  if line:lines.append(line)
  groups.extend(lines[i:i+2] for i in range(0,len(lines),2))
 total=sum(sum(map(len,g)) for g in groups);t=c['t']
 for g in groups:
  e=t+(c['end']-c['t'])*sum(map(len,g))/total;subs.append((t,e,g,c['speaker']));t=e
out=O/('REC CULTO - ANIMATIC.mp4' if draft else 'REC - EL CULTO - DECIDID VOSOTROS.mp4');ff=imageio_ffmpeg.get_ffmpeg_exe()
p=subprocess.Popen([ff,'-v','warning','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','24','-i','-','-i',str(O/'mix.wav'),'-c:v','libx264','-preset','fast','-crf','23' if draft else '20','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-t','267','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
q=W/720
def xy(v):return round(v*q)
for n in range(N):
 t=n/24
 with Image.open(frames/f'f{n:05}.png') as raw:im=raw.convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
 im=ImageEnhance.Color(im).enhance(.65);d=ImageDraw.Draw(im)
 if t<267:
  # REC is a diegetic recording UI; all architecture and antagonist are 3D.
  d.ellipse(tuple(xy(x) for x in [29,33,40,44]),fill='#d66c53');d.text((xy(51),xy(28)),'EN DIRECTO · ADRIÁN + DANI',font=small,fill='#d1d8c8');d.text((W-xy(26),xy(28)),f'02:{13+int(t)//60:02}:{int(t)%60:02}',anchor='ra',font=small,fill='#d1d8c8')
  for x,y,sx,sy in [(22,80,1,1),(698,80,-1,1),(22,1195,1,-1),(698,1195,-1,-1)]:
   d.line([(xy(x+sx*25),xy(y)),(xy(x),xy(y)),(xy(x),xy(y+sy*25))],fill='#87978a',width=max(1,xy(2)))
 if 1.8<=t<4.4:
  d.rectangle(tuple(xy(x) for x in [48,170,672,255]),fill='#111b17');d.text((W/2,xy(210)),'HOY: CAPÍTULO PARANORMAL',anchor='mm',font=F(29),fill='#e1dfca')
 if 122<=t<124:
  d.text((W/2,xy(170)),'SIN SEÑAL',font=F(20),anchor='mm',fill='#d2b89d')
 if t<32:
  d.text((W-xy(28),xy(66)),'83 viendo',font=F(16),anchor='ra',fill='#b7c6b6')
  comments=[(5.5,9,'marta_7: ¡Esa es la casa!'),(17,20,'ruben: Os la recomendamos nosotros'),(25,29,'eva: Enseñadnos la entrada')];comment=next((c[2] for c in comments if c[0]<=t<c[1]),None)
  if comment:
   d.rounded_rectangle(tuple(xy(v) for v in [27,886,625,938]),radius=xy(8),fill='#15221c');d.text((xy(44),xy(910)),comment,font=F(21),anchor='lm',fill='#d9e0d3')
 s=next((s for s in subs if s[0]<=t<s[1]),None)
 if s:
  y=1090;d.rounded_rectangle(tuple(xy(x) for x in [22,y-30,698,y+len(s[2])*39+15]),radius=xy(7),fill='#0b1511');d.text((W/2,xy(y-16)),s[3].upper(),font=F(16),anchor='mm',fill='#d4b58e')
  for j,line in enumerate(s[2]):d.text((W/2,xy(y+j*39)),line,font=font,anchor='mt',fill='#efeee4')
 if t>=246:
  d.rounded_rectangle(tuple(xy(v) for v in [28,120,692,370]),radius=xy(12),fill='#101a16');d.text((W/2,xy(153)),'ESTO ES PARA LOS VIEWERS',anchor='mm',font=F(25),fill='#dfc194')
  for j,line in enumerate(['¿QUÉ HACEMOS?','A · Saltamos por la ventana','y salimos de aquí','B · Intentamos buscar un arma','VOTAD EN LOS COMENTARIOS']):
   d.text((W/2,xy(196+j*34)),line,anchor='mm',font=F(26 if j==0 else 23),fill='#eeeee0')
 if not draft and n in [96,216,360,552,648,792,828,852,1056,1152,1272,1416,1596,1716,2328,2424,2520,2760,3096,3240,3520,3566,3624,3864,4092,4224,4368,4584,4800,5016,5256,5544,5880,6168,6360]:im.save(O/f'qa-{n:04}.jpg')
 p.stdin.write(im.tobytes())
 if n%480==0:print('encode',n,flush=True)
p.stdin.close();assert p.wait()==0;subprocess.run([ff,'-v','error','-i',str(out),'-f','null','-'],check=True)
qa={'file':str(out),'duration':267,'frames':N,'fps':24,'resolution':[W,H],'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'decode':'OK','draft':draft};(O/('draft-qa.json' if draft else 'export-qa.json')).write_text(json.dumps(qa,indent=2));print(qa,flush=True)
