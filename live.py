"""Record a real-time 18 s segment from the Sport Arena Myslenice public parking camera."""
import json,time,torch,cv2,requests,subprocess,tempfile,concurrent.futures,urllib.parse
from pathlib import Path
from ultralytics import YOLO
from ultralytics.nn import tasks
from ultralytics.nn.modules import Conv,C2f,Bottleneck,SPPF,Concat,Detect,DFL
from torch import nn
torch.set_num_threads(3)
cv2.setNumThreads(1)
out=Path('results')
safe=[tasks.DetectionModel,set,nn.Sequential,Conv,nn.Conv2d,nn.BatchNorm2d,nn.SiLU,C2f,nn.ModuleList,Bottleneck,SPPF,nn.MaxPool2d,nn.Upsample,Concat,Detect,DFL]
with torch.serialization.safe_globals(safe):
    checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
net=checkpoint['model']
model=YOLO('yolov8n.yaml')
model.model=net.float().eval()
model.model.args={'task':'detect','imgsz':640}
model.task='detect'
print(model.names,flush=True)
url='https://stream.cam.neopos.pl/cam5/stream.m3u8'
def read(u):
    r=requests.get(u,timeout=30);r.raise_for_status();return r
playlist=read(url).text
chunks=[s for s in playlist.splitlines() if s.endswith('.ts')][-4:]
def fetch(s):
    p=Path(tmp)/Path(s).name
    p.write_bytes(read(urllib.parse.urljoin(url,s)).content)
    return str(p)
with tempfile.TemporaryDirectory() as tmp,concurrent.futures.ThreadPoolExecutor(4) as pool:
    tasks2=[pool.submit(fetch,c) for c in chunks]
    n=positive=0
    writer=cv2.VideoWriter(tmp+'/out.mp4',cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,720))
    for t in tasks2:
        cap=cv2.VideoCapture(t.result())
        rate=cap.get(cv2.CAP_PROP_FPS)
        j=0
        while n<180:
            ok,im=cap.read()
            if not ok:break
            j+=1
            if int(j*10/rate)==int((j-1)*10/rate):continue
            im=cv2.resize(im,(1280,720))
            if n==0:
                for _ in range(3): model.predict(im,imgsz=640,conf=.35,verbose=False)
                start=time.perf_counter()
            time.sleep(max(0,start+n/10-time.perf_counter()))
            tick=time.perf_counter()
            r=model.predict(im,imgsz=640,conf=.35,verbose=False)[0]
            fps=1/(time.perf_counter()-tick)
            frame=r.plot(line_width=2)
            cv2.rectangle(frame,(0,660),(1280,720),(40,28,13),-1)
            cv2.putText(frame,f'VisDrone  /  YOLOv8n     |     Myslenice parking camera     |     {n/10:.1f} s     |     {len(r.boxes)} detections     |     {fps:.1f} inference FPS',(20,699),0,.65,(248,247,235),2,cv2.LINE_AA)
            writer.write(frame);positive+=int(len(r.boxes)>0);n+=1
        cap.release()
        if n==180:break
    elapsed=time.perf_counter()-start
    writer.release()
    print(n,positive,elapsed,flush=True)
    assert n==180 and positive and elapsed<20
    for crf in [26,29,32,35]:
        subprocess.run(['ffmpeg','-y','-v','error','-i',tmp+'/out.mp4','-c:v','libx264','-pix_fmt','yuv420p','-crf',str(crf),'-movflags','+faststart',str(out/'demo.mp4')],check=True)
        if (out/'demo.mp4').stat().st_size<1350000:break
    (out/'stream.json').write_text(json.dumps(dict(source=url,segments=chunks,playlist=playlist,frames=n,positive=positive,elapsed=elapsed),indent=2))
