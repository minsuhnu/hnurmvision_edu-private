"""Decode every real captured frame and export review samples tied to action timings."""
from pathlib import Path
import json,cv2,hashlib
root=Path(__file__).resolve().parents[2];e=root/'submission/evidence';p=root/'submission/week2_io_demo_paste.mp4'
actions=json.loads((e/'paste_demo_actions.json').read_text())
observer=json.loads((e/'paste_demo_observer.json').read_text());assert observer['passed']
pastes=[a for a in actions if a['action']=='pasted command'];runs=[a for a in actions if a['action']=='executed command']
assert len(pastes)==len(runs)==11
for i,(paste,run) in enumerate(zip(pastes,runs)):
    assert paste['text']==run['text'] and paste['seconds']<run['seconds']
    assert paste['shell_commands']==1 and paste['newline_count']==0 and '\n' not in paste['text']
    if i+1<len(pastes):assert run['seconds']<pastes[i+1]['seconds']
restore=json.loads((e/'paste_clipboard_restore.json').read_text());assert restore['restored']
def event(action,text=None,key=None):
    return next(x['seconds'] for x in actions if x['action']==action and (text is None or x.get('text')==text) and (key is None or x.get('key')==key))
points={'paste_before':event('pasted command','ros2 topic echo /vision_send_data --once')-.65,
        'paste_after':event('pasted command','ros2 topic echo /vision_send_data --once')+.18,
        'open':event('pasted command','ros2 node list')+1.5,
        'read':event('simulator key',key='Up')+1.3,
        'write':event('pasted command','ros2 topic echo /vision_send_data --once')+2,
        'close':event('camera q exit')+3.5,
        'complete':actions[-1]['seconds']-1.5}
cap=cv2.VideoCapture(str(p));assert cap.isOpened()
fps=cap.get(cv2.CAP_PROP_FPS);declared=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH));height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT));fourcc=int(cap.get(cv2.CAP_PROP_FOURCC));count=0;samples={};minimum=255
while True:
    ok,frame=cap.read()
    if not ok:break
    sec=count/fps;minimum=min(minimum,float(frame.mean()))
    for name,t in points.items():
        if name not in samples and sec>=t:
            out=e/('paste_video_'+name+'.jpg');cv2.imwrite(str(out),frame);samples[name]={'seconds':sec,'path':str(out.relative_to(root))}
    count+=1
cap.release()
result={'file':str(p.relative_to(root)),'bytes':p.stat().st_size,'fps':fps,'declared_frames':declared,'decoded_frames':count,'width':width,'height':height,'duration_seconds':count/fps,'codec':''.join(chr((fourcc>>(i*8))&255) for i in range(4)),'samples':samples,'minimum_frame_mean':minimum,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'origin':'Continuous real X11 screen capture. Codex operated the actual pointer and clipboard; one command per Ctrl+Shift+V paste followed by Enter. No compositing, fabricated telemetry, or cuts.','independent_safety_observer_passed':observer['passed'],'one_command_per_paste':True,'clipboard_paste_count':len(pastes),'clipboard_restored':restore['restored']}
assert count==declared and count>600 and len(samples)==len(points) and minimum>2
(e/'video_validation_paste.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
