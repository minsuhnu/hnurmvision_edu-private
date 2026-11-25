"""Serve one real clipboard command at a time, then restore the original image/text."""
import gi,sys,json,hashlib
gi.require_version('Gtk','3.0')
from gi.repository import Gtk,Gdk,GLib
clip=Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
original_image=clip.wait_for_image() if clip.wait_is_image_available() else None
original_text=clip.wait_for_text() if original_image is None and clip.wait_is_text_available() else None
original_kind='image' if original_image is not None else ('text' if original_text is not None else 'empty')
original_hash=hashlib.sha256(original_image.get_pixels()).hexdigest() if original_image is not None else None

def emit(data):print(json.dumps(data),flush=True)
def restore():
    if original_image is not None:clip.set_image(original_image)
    elif original_text is not None:clip.set_text(original_text,-1)
    else:clip.clear()
    clip.store()
    restored=True
    if original_image is not None:
        image=clip.wait_for_image()
        restored=image is not None and hashlib.sha256(image.get_pixels()).hexdigest()==original_hash
    elif original_text is not None:restored=clip.wait_for_text()==original_text
    return {'ok':restored,'restored':restored,'original_kind':original_kind}

def receive(source,condition):
    line=sys.stdin.readline()
    if not line:
        restore();Gtk.main_quit();return False
    try:
        request=json.loads(line)
        if request['op']=='set':
            value=request['text']
            if '\n' in value or '\r' in value:raise ValueError('Only one command per clipboard update')
            clip.set_text(value,-1)
            emit({'ok':True,'characters':len(value),'newline_count':0})
        elif request['op']=='restore':
            emit(restore());GLib.timeout_add(300,lambda:(Gtk.main_quit(),False)[1])
        else:raise ValueError('Unknown clipboard operation')
    except Exception as error:emit({'ok':False,'error':str(error)})
    return True
GLib.io_add_watch(sys.stdin,GLib.IO_IN|GLib.IO_HUP,receive)
emit({'ok':True,'ready':True,'original_kind':original_kind});Gtk.main()
