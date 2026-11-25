"""检查采集文件、ROS 像素和预测时间配对，结果另存报告，保留原始元数据。"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import cv2,numpy as np

def sha(data):return hashlib.sha256(data).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('session');p.add_argument('prefix');p.add_argument('ros_log');p.add_argument('output');a=p.parse_args()
    root=Path(a.session);manifest=json.loads((root/'manifest.json').read_text())
    if not manifest['complete']:raise RuntimeError('capture manifest incomplete')
    ros={x['stamp_ns']:x for x in map(json.loads,Path(a.ros_log).read_text().splitlines())}
    records=[];matched=0;geometry=[];poses={}
    for row in csv.DictReader(open(a.prefix+'_poses.csv')):poses[row['frame_uid']]=row
    for item in manifest['frames']:
        meta_bytes=(root/item['metadata_path']).read_bytes();n=json.loads(meta_bytes)
        png=(root/item['image_path']).read_bytes()
        assert sha(meta_bytes)==item['metadata_sha256']
        assert sha(png)==item['image_sha256']==n['image']['sha256']
        image=cv2.imdecode(np.frombuffer(png,np.uint8),cv2.IMREAD_COLOR)
        assert sha(image.tobytes())==n['image']['decoded_BGR_sha256']
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        assert sha(rgb.tobytes())==n['image']['decoded_RGB_sha256']
        assert n['image']['post_noise'] and not n['image']['resize'] and not n['image']['crop'] and not n['image']['overlay']
        assert n['camera']['extracted_view_compared'] and n['camera']['copy_source_compared']
        assert all(t['T_B_from_S']['extraction_id']==n['extraction_id'] for t in n['targets'])
        stamp=n['ros_image_header_stamp'];ns=stamp['sec']*10**9+stamp['nanosec']
        ros_match=ns in ros
        if ros_match:assert ros[ns]['rgb_sha256']==n['image']['decoded_RGB_sha256'];matched+=1
        # Image check uses independent raw BLUE mask, not PnP-estimated poses.
        # The unique GT identity comes only from the evaluation CSV, never feedback.
        row=poses.get(n['frame_uid']);geom=None
        if row and int(row['gt_id'])>=0:
            target=next(t for t in n['targets']if t['armor_id']==int(row['gt_id']))
            C=np.linalg.inv(np.array(n['camera']['T_B_from_C']['matrix']))
            point=(C@np.array(target['T_B_from_O']['matrix']))[:3,3]
            K=np.array(n['camera']['K_actual_from_projection']);uv=K@point;uv=uv[:2]/uv[2]
            x,y=map(int,np.round(uv));radius=65
            left=max(0,x-radius);top=max(0,y-radius);crop=image[top:min(image.shape[0],y+radius),left:min(image.shape[1],x+radius)]
            mask=cv2.threshold(cv2.subtract(crop[:,:,0],crop[:,:,2]),70,255,cv2.THRESH_BINARY)[1]
            contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            lamps=[]
            for contour in contours:
                if cv2.contourArea(contour)<8:continue
                rect=cv2.minAreaRect(contour);lo,hi=sorted(rect[1])
                if lo>=1 and hi>=6 and 2<=hi/lo<=35:
                    lamps.append(np.array(rect[0])+[left,top])
            if len(lamps)>=2:
                pairs=[((lamps[i]+lamps[j])/2,i,j) for i in range(len(lamps)) for j in range(i+1,len(lamps))]
                observed,_,_=min(pairs,key=lambda x:np.linalg.norm(x[0]-uv))
                error=float(np.linalg.norm(observed-uv));assert error<3,'projection/actual lamp midpoint mismatch'
                geom={'time_s':int(n['capture_timestamp']['fixed_time_ns'])*1e-9,'scene':n['scene']['selected_training_target_kind'],
                      'observed':observed.tolist(),'projected_gt':uv.tolist(),'center_error_px':error}
                geometry.append(geom)
        records.append({'frame_uid':n['frame_uid'],'ros_exact_stamp_matched':ros_match,'geometry':geom})
    # During translation, a previous frame's GT projection should fit WORSE than
    # the same extraction's projection. This detects obvious stale-frame pairing.
    same=[];old=[]
    for prev,cur in zip(geometry,geometry[1:]):
        if cur['scene']==prev['scene']==1 and .03<cur['time_s']-prev['time_s']<.3:
            displacement=np.linalg.norm(np.array(cur['projected_gt'])-prev['projected_gt'])
            if displacement>8:
                same.append(cur['center_error_px']);old.append(float(np.linalg.norm(np.array(cur['observed'])-prev['projected_gt'])))
    if not same or np.median(old)<=np.median(same)*5:raise RuntimeError('motion freshness evidence insufficient')
    # Recalculate every prediction error and timestamp interval independently.
    prediction_rows=list(csv.DictReader(open(a.prefix+'_predictions.csv')))
    for row in prediction_rows:
        values={k:float(v) for k,v in row.items()}
        assert abs(values['due_s']-values['issued_s']-.25)<1e-7
        assert values['lower_s']<=values['due_s']<=values['upper_s']
        pred=np.array([values['pred_'+k] for k in 'xyz']);gt=np.array([values['gt_'+k] for k in 'xyz'])
        assert abs(np.linalg.norm(pred-gt)-values['error_m'])<1e-8
    if matched<len(records)*.9:raise RuntimeError('too few exact-stamp ROS pixel matches')
    summary={'manifest_complete':True,'png_metadata_hash_pairs_verified':len(records),'exact_stamp_ros_byte_matches':matched,
       'independent_lamp_projection_checks':len(geometry),'median_same_frame_center_error_px':float(np.median([x['center_error_px']for x in geometry])),
       'motion_freshness_pairs':len(same),'motion_same_frame_median_error_px':float(np.median(same)),
       'motion_previous_frame_median_error_px':float(np.median(old)),
       'prediction_math_and_due_time_checks':len(prediction_rows),'scene_frame_counts':{str(k):sum(x['geometry']is not None and x['geometry']['scene']==k for x in records)for k in [0,1]},
       'limitations':['finite sampled render/packet checks, not a universal GPU synchronization proof',
         'raw conservative metadata flags preserved; external evidence is in this report',
         'projection test checks lamp midpoint and scene motion; subpixel geometric truth not inferred from it'],
       'frames':records}
    Path(a.output).write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items()if k!='frames'},indent=2))
if __name__=='__main__':main()
