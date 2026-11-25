"""采集静止靶和平移靶并录制结果窗口，通过 run_lesson04_acceptance.sh 启动。"""
import argparse,ctypes as C,json,os,subprocess,sys,time
from pathlib import Path
import desktop

ROOT=Path(__file__).resolve().parents[2]
_x_errors=[]
class XError(C.Structure):
    _fields_=[('type',C.c_int),('display',C.c_void_p),('resource',C.c_ulong),('serial',C.c_ulong),
              ('code',C.c_ubyte),('request',C.c_ubyte),('minor',C.c_ubyte)]
@C.CFUNCTYPE(C.c_int,C.c_void_p,C.POINTER(XError))
def _x_error_handler(display,event):
    _x_errors.append((int(event.contents.code),int(event.contents.request)));return 0
desktop.X.XSetErrorHandler.argtypes=[C.c_void_p]
desktop.X.XSetErrorHandler(C.cast(_x_error_handler,C.c_void_p))
def focus(window):
    # GNOME 可能最小化后台窗口，先恢复窗口再尝试获取焦点。
    X=desktop.X;X.XMapRaised.argtypes=[C.c_void_p,C.c_ulong];X.XSync.argtypes=[C.c_void_p,C.c_int]
    X.XGetInputFocus.argtypes=[C.c_void_p,C.POINTER(C.c_ulong),C.POINTER(C.c_int)]
    for _ in range(12):
        _x_errors.clear();X.XMapRaised(desktop.d,window);X.XFlush(desktop.d);time.sleep(.08)
        desktop.focus(window);X.XSync(desktop.d,0)
        actual=C.c_ulong();revert=C.c_int();X.XGetInputFocus(desktop.d,C.byref(actual),C.byref(revert))
        if not _x_errors and actual.value==window:return
    raise RuntimeError('cannot focus mapped application window '+str(window))
def windows():
    X=desktop.X;X.XFetchName.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_char_p)]
    X.XQueryTree.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_ulong),C.POINTER(C.c_ulong),C.POINTER(C.POINTER(C.c_ulong)),C.POINTER(C.c_uint)]
    result=[]
    def walk(w,depth=0):
        r=C.c_ulong();p=C.c_ulong();children=C.POINTER(C.c_ulong)();n=C.c_uint()
        if not X.XQueryTree(desktop.d,w,C.byref(r),C.byref(p),C.byref(children),C.byref(n)):return
        for i in range(n.value):
            v=children[i];name=C.c_char_p();X.XFetchName(desktop.d,v,C.byref(name))
            if name.value:result.append((v,name.value.decode(errors='replace')))
            if depth<2:walk(v,depth+1)
    walk(X.XDefaultRootWindow(desktop.d));return result
def wait_window(name,timeout=20):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        for xid,title in windows():
            if title==name:return xid
        time.sleep(.1)
    raise RuntimeError('window not found: '+name)
def request_close(window):
    # 发送标准关闭消息，让仿真器正常保存并退出。
    X=desktop.X
    X.XInternAtom.argtypes=[C.c_void_p,C.c_char_p,C.c_int];X.XInternAtom.restype=C.c_ulong
    class Message(C.Structure):
        _fields_=[('type',C.c_int),('serial',C.c_ulong),('send_event',C.c_int),('display',C.c_void_p),
                  ('window',C.c_ulong),('message_type',C.c_ulong),('format',C.c_int),('data',C.c_long*5)]
    class Event(C.Union):_fields_=[('message',Message),('pad',C.c_long*24)]
    event=Event();event.message.type=33;event.message.display=desktop.d;event.message.window=window
    event.message.message_type=X.XInternAtom(desktop.d,b'WM_PROTOCOLS',0);event.message.format=32
    event.message.data[0]=X.XInternAtom(desktop.d,b'WM_DELETE_WINDOW',0);event.message.data[1]=0
    X.XSendEvent.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_long,C.POINTER(Event)]
    if not X.XSendEvent(desktop.d,window,0,0,C.byref(event)):raise RuntimeError('WM_DELETE_WINDOW rejected')
    X.XFlush(desktop.d)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run-name',required=True);p.add_argument('--video',default='lesson04_demo.mp4');a=p.parse_args()
    out=ROOT/'submission'/'lesson04_evidence'/a.run_name;out.mkdir(exist_ok=False)
    config=(ROOT/'simulation/simulator/config.toml').read_text().replace('auto_aim_enabled = true','auto_aim_enabled = false')
    (out/'config.toml').write_text(config);quota=out/'quota.txt';quota.write_text('0\n')
    env=os.environ.copy();env['DAEDALUS_AUDIT_TRIGGER_FILE']=str(quota);env['DAEDALUS_AUDIT_MAX_FRAMES']='240';env['RM_DETECTOR']='opencv'
    prefix=out/'live';video=ROOT/'submission'/a.video
    if video.exists():raise RuntimeError('refusing to overwrite existing video')
    children=[];logs=[];simwin=demowin=None;record_stop=out/'recording.stop'
    def launch(args,log,**kwargs):
        f=open(out/log,'w');logs.append(f);proc=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,env=env,**kwargs);children.append(proc);return proc
    actions=[]
    try:
        observer=launch(['/usr/bin/python3',str(ROOT/'submission/tools/lesson04_ros_audit.py'),str(out/'ros_pixels.jsonl'),'--seconds','180'],'ros_observer.log')
        sim=launch([str(ROOT/'simulation/simulator/target/release/daedalus'),'--audit-capture-out',str(out)],'simulator.log',cwd=out)
        simwin=wait_window('daedalus');time.sleep(5)
        sessions=list(out.glob('part2c2_dataset_*'));assert len(sessions)==1
        demo=launch([str(ROOT/'build/lesson04_demo'),str(sessions[0]),str(ROOT/'configs/lesson04.yaml'),str(prefix),'--watch'],'demo.log',cwd=ROOT)
        demowin=wait_window('Lesson04 acceptance');focus(demowin);time.sleep(.3)
        recorder=launch(['/usr/bin/python3',str(ROOT/'submission/tools/record_lesson04_window.py'),str(demowin),str(video),str(record_stop)],'recording.log')
        time.sleep(1.5)
        for number in range(1,241):
            if sim.poll() is not None or demo.poll() is not None or recorder.poll() is not None:raise RuntimeError('live process exited early')
            if number==81:
                focus(simwin);desktop.key('F6');time.sleep(.2);focus(demowin)
                actions.append({'event':'F6 built-in static to translation','monotonic':time.monotonic(),'quota_before':number})
            temp=out/'quota.tmp';temp.write_text(str(number)+'\n');temp.replace(quota)
            # 等待当前 PNG/JSON 写完再申请下一帧，避免写入队列积压。
            until=time.monotonic()+10
            while len(list((sessions[0]/'metadata').glob('*.json')))<number:
                if time.monotonic()>until:raise RuntimeError('capture acknowledgement timed out')
                time.sleep(.01)
            time.sleep(.07)
            if number%50==0:print('Capture requests',number,flush=True)
        time.sleep(1)
        # 先结束录制，再关闭结果窗口和仿真器。
        record_stop.touch();recorder.wait(timeout=10)
        Path(str(prefix)+'.stop').touch();demo.wait(timeout=10)
        request_close(simwin)
        until=time.monotonic()+120
        while sim.poll() is None:
            if time.monotonic()>until:raise RuntimeError('simulator orderly shutdown timed out')
            time.sleep(.2)
        observer.send_signal(2);observer.wait(timeout=5)
        (out/'actions.json').write_text(json.dumps(actions,indent=2))
        (out/'run.json').write_text(json.dumps({'session':str(sessions[0]),'prefix':str(prefix),'video':str(video),
            'returncodes':{'simulator':sim.returncode,'demo':demo.returncode,'recorder':recorder.returncode,'observer':observer.returncode}},indent=2))
        print('RUN_COMPLETE',out,flush=True)
    finally:
        record_stop.touch();Path(str(prefix)+'.stop').touch()
        for proc in reversed(children):
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=5)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
        for f in logs:f.close()
if __name__=='__main__':main()
