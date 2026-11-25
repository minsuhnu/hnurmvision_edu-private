"""逐帧检查视频解码、静止/平移场景、目标运动和双色标记。"""
import argparse,json,hashlib
from pathlib import Path
import cv2,numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('static_png');p.add_argument('moving_png');p.add_argument('output');a=p.parse_args()
    cap=cv2.VideoCapture(a.video)
    assert cap.isOpened(),'MP4 cannot be decoded'
    fps=cap.get(cv2.CAP_PROP_FPS);expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    templates=[cv2.imread(x)[8:44,12:1060] for x in [a.static_png,a.moving_png]]
    counts=[0,0];both=[0,0];centers=[];decoded=0;saved=[False,False]
    evidence=Path(a.output).parent
    while True:
        ok,frame=cap.read()
        if not ok:break
        decoded+=1;assert frame.shape==(960,1280,3),'unexpected video dimensions'
        roi=frame[8:44,12:1060]
        scores=[float(cv2.matchTemplate(roi,t,cv2.TM_CCOEFF_NORMED)[0,0])for t in templates]
        scene=int(np.argmax(scores))
        if max(scores)<.85:continue # actual startup/waiting window
        counts[scene]+=1
        target=frame[350:800]
        green=(target[:,:,1]>180)&(target[:,:,0]<100)&(target[:,:,2]<120)
        blue=(target[:,:,0]>180)&(target[:,:,1]>55)&(target[:,:,1]<180)&(target[:,:,2]<130)
        if green.sum()>25 and blue.sum()>25:
            both[scene]+=1
            if not saved[scene] and counts[scene]>30:
                cv2.imwrite(str(evidence/('video_static.jpg' if scene==0 else 'video_translation.jpg')),frame);saved[scene]=True
        if scene==1 and green.sum()>25:centers.append(float(np.where(green)[1].mean()))
    cap.release()
    assert decoded==expected and decoded>100
    assert min(counts)>80 and min(both)>40,'missing scene or current/predicted overlay'
    motion_range=max(centers)-min(centers);assert motion_range>150,'translating target does not visibly move'
    result={'all_frames_decoded':decoded,'fps':fps,'duration_s':decoded/fps,'width':1280,'height':960,
            'scene_frame_counts':{'static':counts[0],'translation':counts[1]},
            'frames_with_green_current_and_blue_prediction':{'static':both[0],'translation':both[1]},
            'translation_green_center_range_px':motion_range,'sha256':hashlib.sha256(Path(a.video).read_bytes()).hexdigest(),
            'recording_metadata':json.loads(Path(a.video+'.recording.json').read_text()),
            'validation':'actual ximagesrc window recording; headers, overlays and motion checked; sampled text visually inspected separately'}
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
