"""Read-only independent safety/exit observer; never clicks or publishes commands."""
import argparse,json,time
from pathlib import Path
import rclpy
from rclpy.qos import qos_profile_sensor_data
from hnurm_interfaces.msg import VisionSendData,VisionRecvData
p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args()
rclpy.init();n=rclpy.create_node('week2_mouse_demo_observer');start=time.monotonic()
commands=[];poses=[];seen=False;gone=None
sub=n.create_subscription(VisionSendData,'/vision_send_data',lambda m:commands.append([time.monotonic()-start,m.target_state.data,m.target_distance]),qos_profile_sensor_data)
fb=n.create_subscription(VisionRecvData,'/vision_receive_data',lambda m:poses.append([time.monotonic()-start,m.yaw,m.pitch,m.bullet_speed.data]),qos_profile_sensor_data)
while time.monotonic()-start<180:
    rclpy.spin_once(n,timeout_sec=.03)
    if commands:seen=True
    if seen and n.count_publishers('/vision_send_data')==0:
        if gone is None:gone=time.monotonic()
        if time.monotonic()-gone>7:break
    else:gone=None
end=time.monotonic();last=commands[-1] if commands else None
r={'observed_command_count':len(commands),'all_states':sorted(set(c[1] for c in commands)),
   'last_command':last,'publishers_at_end':n.count_publishers('/vision_send_data'),
   'seconds_since_last_command':end-start-last[0] if last else None,
   'yaw_range_deg':[min(p[1] for p in poses),max(p[1] for p in poses)] if poses else None,
   'pitch_range_deg':[min(p[2] for p in poses),max(p[2] for p in poses)] if poses else None,
   'bullet_speed_values':sorted(set(p[3] for p in poses)),'commands_after_publisher_gone':sum(c[0]>(gone-start) for c in commands) if gone else None}
r['passed']=bool(commands and r['all_states']==[0] and last[1:]==[0,0.0] and r['publishers_at_end']==0 and r['seconds_since_last_command']>6 and r['commands_after_publisher_gone']==0)
Path(a.output).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));n.destroy_node();rclpy.shutdown()
if not r['passed']:raise SystemExit(1)
