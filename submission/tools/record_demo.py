"""Record a real X11 desktop demonstration; does not synthesize ROS data or frames."""
import subprocess,time,re,threading,sys,os
from pathlib import Path
import desktop
ROOT=Path(__file__).resolve().parents[2]; os.chdir(ROOT)

def find(title):
    tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
    clients=set(re.findall(r'0x[0-9a-f]+',subprocess.check_output(['xprop','-root','_NET_CLIENT_LIST'],text=True)))
    matches=re.findall(r'(0x[0-9a-f]+) "'+re.escape(title)+r'"[^\n]*? (\d+)x(\d+)',tree)
    matches=[m for m in matches if m[0] in clients]
    if not matches: return None
    return int(max(matches,key=lambda m:int(m[1])*int(m[2]))[0],16)

def waitwindow(title):
    for _ in range(100):
        w=find(title)
        if w: return w
        time.sleep(.15)
    raise RuntimeError('missing window '+title)

def terminal(title,command):
    subprocess.run(['gnome-terminal','--window','--title='+title,'--geometry=100x22','--working-directory='+str(ROOT),'--','bash','-c',command],check=True)
    return waitwindow(title)
# Hide only task-related previous terminals and this chat for the recording.
desktop.X.XIconifyWindow.argtypes=[desktop.C.c_void_p,desktop.C.c_ulong,desktop.C.c_int]
clients=re.findall(r'0x[0-9a-f]+',subprocess.check_output(['xprop','-root','_NET_CLIENT_LIST'],text=True))
for wid in clients:
    props=subprocess.check_output(['xprop','-id',wid,'WM_CLASS'],text=True)
    # All GNOME terminals in this session were created by this task.
    if 'gnome-terminal-server' in props:
        desktop.X.XIconifyWindow(desktop.d,int(wid,16),0)
w=find('ChatGPT')
if w: desktop.X.XIconifyWindow(desktop.d,w,0)
desktop.X.XFlush(desktop.d)
Path('/tmp/week2_demo_ready').unlink(missing_ok=True)
Path('/tmp/week2_demo_verified').unlink(missing_ok=True)
run_label=str(int(time.time()))
v=terminal('Week2 ROS Verification '+run_label,'submission/tools/demo_verify.sh; echo Verification-exit=$?; exec bash')
desktop.move(v,1040,830,1490,715)
# Recording begins before the simulator and training program launch.
record=subprocess.Popen(['/usr/bin/python3','submission/tools/desktop.py','capture','submission/week2_io_demo.mp4','82'],stdout=open('submission/evidence/recording.log','w'),stderr=subprocess.STDOUT)
time.sleep(3)
s=terminal('Week2 Simulator Demo '+run_label,'./scripts/run_simulator.sh 2>&1 | tee submission/evidence/demo_simulator.log; echo Simulator-exit=${PIPESTATUS[0]}; exec bash')
desktop.move(s,30,70,1190,690)
sim=waitwindow('daedalus');desktop.move(sim,8,70,1230,692)
time.sleep(3)
t=terminal('Week2 Training Demo '+run_label,'./scripts/run_training.sh 2>&1 | tee submission/evidence/demo_training.log; echo Training-exit=${PIPESTATUS[0]}; exec bash')
desktop.move(t,1260,70,1270,710)
cam=waitwindow('RoboMaster training');desktop.move(cam,30,810,960,720)
for w in [sim,cam,t,v]: desktop.X.XRaiseWindow(desktop.d,w)
desktop.X.XFlush(desktop.d)
Path('/tmp/week2_demo_ready').touch()
time.sleep(5)
# Physical X11 keyboard events delivered to the actual simulator window.
desktop.focus(sim);time.sleep(.3);desktop.key('F5');time.sleep(1)
for name,hold in [('Right',.09),('Up',.07),('Left',.09),('Down',.07)]:
    assert find('RoboMaster training'), 'training closed before Read demonstration'
    desktop.key(name,hold);time.sleep(2)
# Further movement proves continuous updates throughout the Read section.
desktop.key('Right',.07);time.sleep(2);desktop.key('Left',.07)
# Verification terminal executes ros2 echo, then triggers q and checks independent silence.
record.wait(timeout=100)
assert record.returncode==0
assert Path('/tmp/week2_demo_verified').exists(), 'verification did not complete'
print('Real desktop demo recorded successfully.',flush=True)
