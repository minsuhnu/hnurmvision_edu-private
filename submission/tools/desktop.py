"""Existing X11/GStreamer only: actual desktop capture and simulator keyboard input."""
import ctypes as C
import time
import sys
import os
import gi

gi.require_version('Gst','1.0')
from gi.repository import Gst
Gst.init(None)
X=C.CDLL('libX11.so.6'); T=C.CDLL('libXtst.so.6')
X.XOpenDisplay.restype=C.c_void_p; d=X.XOpenDisplay(None)
X.XStringToKeysym.argtypes=[C.c_char_p]; X.XStringToKeysym.restype=C.c_ulong
X.XKeysymToKeycode.argtypes=[C.c_void_p,C.c_ulong]
X.XSetInputFocus.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_ulong]
X.XRaiseWindow.argtypes=[C.c_void_p,C.c_ulong]
X.XMoveResizeWindow.argtypes=[C.c_void_p,C.c_ulong,C.c_int,C.c_int,C.c_uint,C.c_uint]
X.XFlush.argtypes=[C.c_void_p]
T.XTestFakeKeyEvent.argtypes=[C.c_void_p,C.c_uint,C.c_int,C.c_ulong]
T.XTestFakeMotionEvent.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_ulong]
T.XTestFakeButtonEvent.argtypes=[C.c_void_p,C.c_uint,C.c_int,C.c_ulong]
X.XQueryPointer.argtypes=[C.c_void_p,C.c_ulong,C.POINTER(C.c_ulong),C.POINTER(C.c_ulong),C.POINTER(C.c_int),C.POINTER(C.c_int),C.POINTER(C.c_int),C.POINTER(C.c_int),C.POINTER(C.c_uint)]
X.XDefaultRootWindow.argtypes=[C.c_void_p]; X.XDefaultRootWindow.restype=C.c_ulong

def pointer():
    root=C.c_ulong(); child=C.c_ulong(); rx=C.c_int(); ry=C.c_int()
    wx=C.c_int(); wy=C.c_int(); mask=C.c_uint()
    assert X.XQueryPointer(d,X.XDefaultRootWindow(d),C.byref(root),C.byref(child),C.byref(rx),C.byref(ry),C.byref(wx),C.byref(wy),C.byref(mask))
    return rx.value,ry.value

def mouse_to(x,y,duration=.65):
    start_x,start_y=pointer()
    steps=max(2,int(duration*60))
    for i in range(1,steps+1):
        t=i/steps; t=t*t*(3-2*t)
        T.XTestFakeMotionEvent(d,-1,round(start_x+(x-start_x)*t),round(start_y+(y-start_y)*t),0)
        X.XFlush(d);time.sleep(duration/steps)

def click(x,y):
    mouse_to(x,y);time.sleep(.15)
    T.XTestFakeButtonEvent(d,1,1,0);X.XFlush(d);time.sleep(.09)
    T.XTestFakeButtonEvent(d,1,0,0);X.XFlush(d);time.sleep(.25)

def chord(modifiers,name,seconds=.055):
    codes=[X.XKeysymToKeycode(d,X.XStringToKeysym(m.encode())) for m in modifiers]
    try:
        for code in codes:T.XTestFakeKeyEvent(d,code,1,0)
        X.XFlush(d);key(name,seconds)
    finally:
        for code in reversed(codes):T.XTestFakeKeyEvent(d,code,0,0)
        X.XFlush(d)


def type_text(value,interval=.045):
    # Real key events; no clipboard changes and no shell text painted onto the video.
    punctuation={' ':'space','.':'period','/':'slash','-':'minus','_':'underscore',
                 ':':'colon',';':'semicolon','|':'bar','>':'greater','<':'less',
                 '=':'equal','?':'question','$':'dollar',"'":'apostrophe','"':'quotedbl',
                 '&':'ampersand','(':'parenleft',')':'parenright','#':'numbersign',
                 '\\':'backslash','!':'exclam','~':'asciitilde'}
    shifted=set('_:|><"?+$&()#!~')
    shift=X.XKeysymToKeycode(d,X.XStringToKeysym(b'Shift_L'))
    for char in value:
        name=punctuation.get(char,char)
        k=X.XKeysymToKeycode(d,X.XStringToKeysym(name.encode()))
        if not k: raise ValueError('Unsupported key '+repr(char))
        use_shift=char.isupper() or char in shifted
        if use_shift:T.XTestFakeKeyEvent(d,shift,1,0)
        T.XTestFakeKeyEvent(d,k,1,0);X.XFlush(d);time.sleep(.025)
        T.XTestFakeKeyEvent(d,k,0,0)
        if use_shift:T.XTestFakeKeyEvent(d,shift,0,0)
        X.XFlush(d);time.sleep(interval)

def focus(w):
    X.XRaiseWindow(d,w); X.XSetInputFocus(d,w,1,0); X.XFlush(d)
def key(name,seconds=.1):
    k=X.XKeysymToKeycode(d,X.XStringToKeysym(name.encode()))
    T.XTestFakeKeyEvent(d,k,1,0); X.XFlush(d); time.sleep(seconds)
    T.XTestFakeKeyEvent(d,k,0,0); X.XFlush(d)
def move(w,x,y,width,height):
    X.XMoveResizeWindow(d,w,x,y,width,height); X.XFlush(d)
def capture(path,seconds=0,stop_file=None):
    import cv2
    import numpy as np
    pipe=Gst.parse_launch('ximagesrc use-damage=false show-pointer=true ! video/x-raw,framerate=15/1 ! videoscale ! videoconvert ! video/x-raw,format=BGR,width=1600,height=1000 ! appsink name=sink max-buffers=2 drop=true sync=false')
    sink=pipe.get_by_name('sink'); pipe.set_state(Gst.State.PLAYING)
    writer=None
    if seconds:
        writer=cv2.VideoWriter(path,cv2.VideoWriter_fourcc(*'avc1'),15,(1600,1000))
        assert writer.isOpened()
    frames=0; start=time.monotonic()
    try:
        while True:
            sample=sink.emit('try-pull-sample',2*Gst.SECOND)
            if sample is None: raise RuntimeError('desktop capture timed out')
            buf=sample.get_buffer(); ok,info=buf.map(Gst.MapFlags.READ)
            try:
                frame=np.frombuffer(info.data,dtype=np.uint8).reshape(1000,1600,3)
                if writer: writer.write(frame)
                else: cv2.imwrite(path,frame)
            finally: buf.unmap(info)
            frames+=1
            if not seconds or time.monotonic()-start>=seconds or (stop_file and os.path.exists(stop_file)): break
    finally:
        pipe.set_state(Gst.State.NULL)
        if writer: writer.release()
    print(f'Captured {frames} real desktop frames in {time.monotonic()-start:.2f}s: {path}',flush=True)
if __name__=='__main__':
    if sys.argv[1]=='capture': capture(sys.argv[2],float(sys.argv[3]) if len(sys.argv)>3 else 0,sys.argv[4] if len(sys.argv)>4 else None)
    elif sys.argv[1]=='move': move(*[int(x,0) for x in sys.argv[2:]])
    elif sys.argv[1]=='key':
        focus(int(sys.argv[2],0)); time.sleep(.2)
        key(sys.argv[3],float(sys.argv[4]) if len(sys.argv)>4 else .1)
