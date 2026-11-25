"""独立观察最后一条STOP、关闭后静默与DDS发布器释放；不发送ROS消息。"""
import time,json,sys,os,signal,subprocess,re
import rclpy
from rclpy.qos import qos_profile_sensor_data
from hnurm_interfaces.msg import VisionSendData
rclpy.init(); node=rclpy.create_node('week2_close_observer'); events=[]
start=time.monotonic()
sub=node.create_subscription(VisionSendData,'/vision_send_data',lambda m:events.append([time.monotonic()-start,m.target_state.data,m.target_distance]),qos_profile_sensor_data)
triggered=False
while time.monotonic()-start<9:
    rclpy.spin_once(node,timeout_sec=.02)
    if not triggered and time.monotonic()-start>=3:
        triggered=True
        if sys.argv[1]=='q':
            tree=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
            win=re.search(r'(0x[0-9a-f]+) "RoboMaster training"',tree).group(1)
            subprocess.run(['/usr/bin/python3','submission/tools/desktop.py','key',win,'q'],check=True)
        else:
            for entry in os.scandir('/proc'):
                if entry.name.isdigit():
                    try:
                        if open(entry.path+'/comm').read().strip()=='training': os.kill(int(entry.name),signal.SIGINT)
                    except FileNotFoundError:pass
        print('Exit triggered:',sys.argv[1],flush=True)
result={'trigger':sys.argv[1],'trigger_at_seconds':3,'observed_messages':len(events),'last_events':events[-10:],'last_message':events[-1] if events else None,'messages_after_4s':sum(x[0]>4 for x in events),'publishers_after_exit':node.count_publishers('/vision_send_data')}
print(json.dumps(result,indent=2)); open(sys.argv[2],'w').write(json.dumps(result,indent=2))
assert events and events[-1][1:]==[0,0.0] and result['messages_after_4s']==0 and result['publishers_after_exit']==0
node.destroy_node();rclpy.shutdown()
