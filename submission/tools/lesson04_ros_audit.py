"""记录原 ROS 图像的像素哈希，按精确 header 时间戳与采集文件匹配。"""
import argparse, hashlib, json, time
import rclpy
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data

def main():
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--seconds',type=float,default=70);a=p.parse_args()
    rclpy.init();node=rclpy.create_node('lesson04_exact_pixel_observer')
    with open(a.output,'w') as f:
        def receive(m):
            if m.encoding!='rgb8' or m.step!=m.width*3:raise RuntimeError('unsupported raw image layout')
            f.write(json.dumps({'stamp_ns':m.header.stamp.sec*10**9+m.header.stamp.nanosec,
                'rgb_sha256':hashlib.sha256(bytes(m.data)).hexdigest(),'width':m.width,'height':m.height})+'\n');f.flush()
        sub=node.create_subscription(Image,'/image_raw',receive,qos_profile_sensor_data)
        until=time.monotonic()+a.seconds
        try:
            while time.monotonic()<until:rclpy.spin_once(node,timeout_sec=.1)
        except KeyboardInterrupt:pass
    node.destroy_subscription(sub);node.destroy_node()
    if rclpy.ok():rclpy.shutdown()
if __name__=='__main__':main()
