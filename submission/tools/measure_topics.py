"""Read-only ROS subscriber: repeatable rates, transport age and command safety."""
import argparse,json,time,statistics,os
from pathlib import Path
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from hnurm_interfaces.msg import VisionRecvData,VisionSendData
p=argparse.ArgumentParser(); p.add_argument('output'); p.add_argument('--seconds',type=float,default=20); a=p.parse_args()
rclpy.init(); n=rclpy.create_node('week2_readonly_meter')
arrivals={x:[] for x in ['image','feedback','command']}; ages={x:[] for x in arrivals}; poses=[]; states={}; image_info={}; rss=[]
start=time.monotonic(); warmup=2

def cb(kind,msg):
    now=time.monotonic()
    if now-start<warmup: return
    arrivals[kind].append(now)
    stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
    if stamp: ages[kind].append((time.time()-stamp)*1000)
    if kind=='image': image_info.update(width=msg.width,height=msg.height,encoding=msg.encoding,step=msg.step)
    if kind=='feedback': poses.append([now-start,msg.yaw,msg.pitch,msg.bullet_speed.data])
    if kind=='command':
        key=str(msg.target_state.data); states[key]=states.get(key,0)+1
        if msg.target_state.data==2: raise RuntimeError('Unexpected FIRE')
        last_command.update(state=msg.target_state.data,distance=msg.target_distance,yaw=msg.yaw,pitch=msg.pitch,frame=msg.header.frame_id,t=now-start)
last_command={}
subs=[n.create_subscription(t,topic,lambda m,k=key:cb(k,m),qos_profile_sensor_data) for t,topic,key in [(Image,'/image_raw','image'),(VisionRecvData,'/vision_receive_data','feedback'),(VisionSendData,'/vision_send_data','command')]]
last_rss=0
while time.monotonic()-start < a.seconds+warmup:
    rclpy.spin_once(n,timeout_sec=.05)
    if time.monotonic()-last_rss>1:
        last_rss=time.monotonic()
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit(): continue
            try:
                if (entry/'comm').read_text().strip()=='training':
                    kb=int((entry/'status').read_text().split('VmRSS:')[1].split()[0]); rss.append([last_rss-start,kb])
            except (FileNotFoundError,ProcessLookupError,PermissionError,IndexError): pass

def stats(xs):
    if not xs:return {}
    v=sorted(xs);return dict(count=len(xs),mean=statistics.mean(xs),p95=v[min(len(v)-1,int(len(v)*.95))],max=max(xs),min=min(xs))
result={'measurement_seconds':a.seconds,'warmup_seconds':warmup,'image':image_info,'rates':{},'age_ms':{k:stats(v) for k,v in ages.items()},'command_states':states,'last_command':last_command,'poses':poses,'training_rss_kb':rss}
for k,v in arrivals.items():
    gaps=[y-x for x,y in zip(v,v[1:])];result['rates'][k]={'messages':len(v),'hz':(len(v)-1)/(v[-1]-v[0]) if len(v)>1 else 0,'interval_ms':stats([x*1000 for x in gaps])}
Path(a.output).write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k not in ['poses','training_rss_kb']},indent=2));n.destroy_node();rclpy.shutdown()
