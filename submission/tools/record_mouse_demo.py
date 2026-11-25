"""Real mouse clicks and typed commands, captured continuously. Agent operated demo."""
import os,re,subprocess,time,json
from pathlib import Path
import desktop
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
E=ROOT/'submission/evidence'; label=str(int(time.time()));events=[];start=None
stop_file=Path('/tmp/week2_mouse_capture_stop');stop_file.unlink(missing_ok=True)
original_engine=os.environ.get('WEEK2_RESTORE_IBUS_ENGINE',subprocess.check_output(['ibus','engine'],text=True).strip())
successful=False

def english_keyboard():
    subprocess.run(['ibus','engine','xkb:us::eng'],check=True,stdout=subprocess.DEVNULL)
    time.sleep(.12)

def stamp(action,**data):
    events.append({'seconds':round(time.monotonic()-start,3) if start else None,'action':action,**data})
    (E/'mouse_demo_actions.json').write_text(json.dumps(events,indent=2))

def find(title):
    clients=set(re.findall(r'0x[0-9a-f]+',subprocess.check_output(['xprop','-root','_NET_CLIENT_LIST'],text=True)))
    tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
    matches=re.findall(r'(0x[0-9a-f]+) "'+re.escape(title)+r'"[^\n]*? (\d+)x(\d+)',tree)
    matches=[m for m in matches if m[0] in clients]
    return int(max(matches,key=lambda m:int(m[1])*int(m[2]))[0],16) if matches else None

def wait_window(title):
    for _ in range(150):
        w=find(title)
        if w:return w
        time.sleep(.1)
    raise RuntimeError('Window missing: '+title)

def terminal(title,name,x,y,w,h):
    title=title+' '+label
    # A normal interactive shell. script records exactly what the terminal displays.
    command='sleep 0.8; exec script -q -f '+str(E/('mouse_'+name+'.terminal.log'))+' -c bash'
    subprocess.run(['gnome-terminal','--window','--title='+title,'--geometry=100x22','--working-directory='+str(ROOT),'--','bash','-c',command],check=True)
    wid=wait_window(title);desktop.move(wid,x,y,w,h);return wid

def ensure_active(w):
    active=int(re.findall(r'0x[0-9a-f]+',subprocess.check_output(['xprop','-root','_NET_ACTIVE_WINDOW'],text=True))[0],16)
    if active!=w:raise RuntimeError('Focus changed; refusing to type into an unintended window')

def cmd(w,x,y,value,pause=1):
    desktop.click(x,y);ensure_active(w);english_keyboard();stamp('mouse click terminal',x=x,y=y)
    desktop.type_text(value);stamp('typed command',text=value)
    ensure_active(w);desktop.key('Return',.06);time.sleep(pause)

def click_sim(w):
    desktop.click(1050,690);ensure_active(w);english_keyboard();stamp('mouse click simulator',x=1050,y=690)

def hold(name,seconds):
    desktop.key(name,seconds);stamp('simulator key',key=name,hold_seconds=seconds);time.sleep(1.7)

# Prepare only this task's windows before recording. No product source/config changes.
desktop.X.XIconifyWindow.argtypes=[desktop.C.c_void_p,desktop.C.c_ulong,desktop.C.c_int]
for wid in re.findall(r'0x[0-9a-f]+',subprocess.check_output(['xprop','-root','_NET_CLIENT_LIST'],text=True)):
    props=subprocess.check_output(['xprop','-id',wid,'WM_CLASS'],text=True)
    if 'gnome-terminal-server' in props:desktop.X.XIconifyWindow(desktop.d,int(wid,16),0)
chat=find('ChatGPT')
if chat:desktop.X.XIconifyWindow(desktop.d,chat,0)
desktop.X.XFlush(desktop.d)
s=terminal('Simulator terminal','simulator',20,70,1200,690)
t=terminal('Training terminal','training',1260,70,1270,710)
v=terminal('ROS terminal','ros',1040,830,1490,715)
time.sleep(1.5)
observer=subprocess.Popen(['submission/tools/ros_env.sh','/usr/bin/python3','submission/tools/observe_mouse_demo.py',str(E/'mouse_demo_observer.json')],stdout=open(E/'mouse_demo_observer.log','w'),stderr=subprocess.STDOUT)
record=subprocess.Popen(['/usr/bin/python3','submission/tools/desktop.py','capture','submission/week2_io_demo_hands_on.mp4','180',str(stop_file)],stdout=open(E/'mouse_recording.log','w'),stderr=subprocess.STDOUT)
start=time.monotonic();stamp('recording started',operator='Codex through actual X11 mouse and keyboard events')
try:
    time.sleep(1.3)
    cmd(s,600,350,'pwd',1.1)
    cmd(s,600,350,'./scripts/run_simulator.sh',.8)
    sim=wait_window('daedalus');desktop.move(sim,8,70,1230,692);stamp('simulator scene opened');time.sleep(2)
    cmd(t,1850,430,'./scripts/run_training.sh',.5)
    cam=wait_window('RoboMaster training');desktop.move(cam,30,810,960,720)
    stamp('camera window opened');time.sleep(2)
    cmd(v,1800,1140,'source /opt/ros/humble/setup.bash',.5)
    cmd(v,1800,1140,'source simulation/install_interfaces/setup.bash',.5)
    cmd(v,1800,1140,'export ROS_DOMAIN_ID=89',.5)
    cmd(v,1800,1140,'ros2 node list',2)
    cmd(v,1800,1140,'ros2 topic list',2.5)
    click_sim(sim);hold('F5',.08)
    hold('Right',.10);hold('Up',.07)
    # Pointer also visits the live image; this is a real click, not an overlay.
    desktop.click(430,1100);stamp('mouse click live camera',x=430,y=1100);time.sleep(1.4)
    click_sim(sim);hold('Left',.10);hold('Down',.07)
    cmd(v,1800,1140,'ros2 topic echo /vision_send_data --once',4)
    # Revisit the two windows naturally so yaw/pitch and live feedback remain visible.
    click_sim(sim);hold('Right',.055);hold('Left',.055)
    desktop.click(430,1100);stamp('mouse click camera to close',x=430,y=1100);time.sleep(.6)
    ensure_active(cam);english_keyboard();desktop.key('q',.08);stamp('camera q exit');time.sleep(1.5)
    cmd(t,1850,430,'echo $?',2)
    cmd(v,1800,1140,'ros2 node list',2.5)
    observer.wait(timeout=15)
    result=json.loads((E/'mouse_demo_observer.json').read_text());assert result['passed']
    stamp('independent exit observer passed');successful=True;time.sleep(2)
finally:
    stop_file.touch();record.wait(timeout=15)
    if not successful and observer.poll() is None:observer.terminate()
    subprocess.run(['ibus','engine',original_engine],check=False)
assert record.returncode==0
stamp('recording finished')
print('Real mouse/keyboard demo completed; independent STOP and silence checks passed.')
