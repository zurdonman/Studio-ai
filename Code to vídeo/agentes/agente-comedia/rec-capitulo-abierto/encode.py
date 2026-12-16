from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageEnhance
import json,subprocess,sys,hashlib,re
import imageio_ffmpeg
O=Path('video/out/rec-capitulo-abierto');draft='--draft' in sys.argv;frames=O/('draft/frames' if draft else 'frames');W,H=(360,640) if draft else (720,1280);N=2880;P=json.loads((O/'timeline.json').read_text());F=lambda n:ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',max(9,round(n*W/720)));font=F(28);small=F(18)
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
out=O/('REC NO BAJES - ANIMATIC.mp4' if draft else 'REC - NO BAJES - CAPITULO ABIERTO.mp4');ff=imageio_ffmpeg.get_ffmpeg_exe()
p=subprocess.Popen([ff,'-v','warning','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','24','-i','-','-i',str(O/'mix.wav'),'-c:v','libx264','-preset','fast','-crf','23' if draft else '20','-pix_fmt','yuv420p','-c:a','aac','-b:a','160k','-t','120','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
q=W/720
def xy(v):return round(v*q)
for n in range(N):
 t=n/24
 with Image.open(frames/f'f{n:05}.png') as raw:im=raw.convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
 im=ImageEnhance.Color(im).enhance(.65);d=ImageDraw.Draw(im)
 if t<119:
  # REC is a diegetic recording UI; all architecture and antagonist are 3D.
  d.ellipse(tuple(xy(x) for x in [29,33,40,44]),fill='#d66c53');d.text((xy(51),xy(28)),'REC  ·  ARCHIVO COMPARTIDO',font=small,fill='#d1d8c8');d.text((W-xy(26),xy(28)),f'02:{13+int(t)//60:02}:{int(t)%60:02}',anchor='ra',font=small,fill='#d1d8c8')
  for x,y,sx,sy in [(22,80,1,1),(698,80,-1,1),(22,1195,1,-1),(698,1195,-1,-1)]:
   d.line([(xy(x+sx*25),xy(y)),(xy(x),xy(y)),(xy(x),xy(y+sy*25))],fill='#87978a',width=max(1,xy(2)))
 if .4<=t<3.2:
  d.rectangle(tuple(xy(x) for x in [48,170,672,255]),fill='#111b17');d.text((W/2,xy(210)),'NO ABRAS EL DIRECTO',anchor='mm',font=F(34),fill='#e1dfca')
 if 92<=t<94:
  d.text((W/2,xy(170)),'SIN SEÑAL',font=F(20),anchor='mm',fill='#d2b89d')
 s=next((s for s in subs if s[0]<=t<s[1]),None)
 if s:
  y=1090;d.rounded_rectangle(tuple(xy(x) for x in [22,y-30,698,y+len(s[2])*39+15]),radius=xy(7),fill='#0b1511');d.text((W/2,xy(y-16)),s[3].upper(),font=F(16),anchor='mm',fill='#d4b58e')
  for j,line in enumerate(s[2]):d.text((W/2,xy(y+j*39)),line,font=font,anchor='mt',fill='#efeee4')
 if t>=119:
  im=Image.new('RGB',(W,H),'#040806');d=ImageDraw.Draw(im);d.text((W/2,xy(570)),'CONTINUARÁ',anchor='mm',font=F(29),fill='#c9d5c5');d.text((W/2,xy(627)),'Todavía siguen dentro.',anchor='mm',font=F(22),fill='#819780')
 if not draft and n in [48,240,426,522,612,726,1008,1104,1320,1490,1578,1660,1780,1880,2080,2240,2440,2670,2760,2832]:im.save(O/f'qa-{n:04}.jpg')
 p.stdin.write(im.tobytes())
 if n%480==0:print('encode',n,flush=True)
p.stdin.close();assert p.wait()==0;subprocess.run([ff,'-v','error','-i',str(out),'-f','null','-'],check=True)
qa={'file':str(out),'duration':120,'frames':N,'fps':24,'resolution':[W,H],'bytes':out.stat().st_size,'sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'decode':'OK','draft':draft};(O/('draft-qa.json' if draft else 'export-qa.json')).write_text(json.dumps(qa,indent=2));print(qa,flush=True)
