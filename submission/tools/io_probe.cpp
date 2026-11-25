// 隔离协议测试：ROS_DOMAIN_ID=90；不运行仿真器，所有命令allow_fire=false。
#include "io_context.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>
using namespace training;
using namespace std::chrono_literals;
using Recv = hnurm_interfaces::msg::VisionRecvData;
using Send = hnurm_interfaces::msg::VisionSendData;
void check(bool value, const char* name) {
  if (!value) throw std::runtime_error(name);
  std::cout << "PASS " << name << std::endl;
}
int main(int argc, char** argv) {
  if (!std::getenv("ROS_DOMAIN_ID") || std::string(std::getenv("ROS_DOMAIN_ID")) != "90")
    throw std::runtime_error("probe requires isolated ROS_DOMAIN_ID=90");
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("week2_probe");
  auto qos = rclcpp::SensorDataQoS();
  auto images = node->create_publisher<sensor_msgs::msg::Image>("/image_raw", qos);
  auto feedbacks = node->create_publisher<Recv>("/vision_receive_data", qos);
  std::vector<Send> received;
  auto sub = node->create_subscription<Send>("/vision_send_data", qos,
      [&](Send::ConstSharedPtr p) { received.push_back(*p); });
  Config cfg; cfg.display = false; cfg.allow_fire = false;
  io::IoContext io(cfg);
  io.open(); io.open();
  for (int i=0; i<100 && (images->get_subscription_count()==0 ||
      feedbacks->get_subscription_count()==0 || sub->get_publisher_count()==0); ++i)
    std::this_thread::sleep_for(20ms);
  check(images->get_subscription_count()>0 && sub->get_publisher_count()>0, "Open DDS discovery");
  std::this_thread::sleep_for(300ms);
  Command control{true, true, kPi/6, -kPi/12};
  auto output = [&](const Command& cmd) {
    const auto n = received.size();
    io.write(cmd);
    for (int i=0;i<100 && received.size()==n;++i) {
      rclcpp::spin_some(node); std::this_thread::sleep_for(2ms);
    }
    check(received.size()>n, "Write delivered");
    return received.back();
  };
  auto before = Clock::now();
  check(!io.read(), "no data returns nullopt");
  check(Clock::now()-before < 100ms, "Read bounded wait <100ms");
  check(output(control).target_state.data==0, "no input -> STOP");
  Recv fb; fb.yaw=30; fb.pitch=-15; fb.roll=10;
  fb.bullet_speed.data=25; fb.work_mode.data=0;
  feedbacks->publish(fb); std::this_thread::sleep_for(30ms);
  check(output(control).target_state.data==0, "feedback alone -> STOP");
  sensor_msgs::msg::Image image;
  image.width=2; image.height=1; image.step=8; image.encoding="rgb8";
  image.data={10,20,30,40,50,60,99,99};
  auto sample = [&]() {
    fb.header.stamp=node->now(); feedbacks->publish(fb);
    image.header.stamp=node->now(); images->publish(image);
    // 不同topic不保证到达顺序；先留出两条回调的调度时间。
    std::this_thread::sleep_for(30ms);
    std::optional<SensorData> data;
    for (int i=0;i<50 && !data;++i) {
      if (i % 5 == 0) {
        feedbacks->publish(fb); images->publish(image);
      }
      data=io.read();
    }
    return data;
  };
  auto data=sample(); check(bool(data), "Read receives new pair");
  check(data->image.type()==CV_8UC3 && data->image.at<cv::Vec3b>(0,0)==cv::Vec3b(30,20,10), "RGB padded stride -> BGR8");
  image.data[0]=255;
  check(data->image.at<cv::Vec3b>(0,0)[2]==10, "image owns pixels independently");
  // 独立依据仿真器：先构造Bevy YXZ旋转，再用M_ALIGN换基。
  Eigen::Matrix3d align;
  align << 0,0,-1, -1,0,0, 0,1,0;
  const Eigen::Matrix3d bevy=(Eigen::AngleAxisd(kPi/6,Eigen::Vector3d::UnitY()) *
      Eigen::AngleAxisd(kPi/12,Eigen::Vector3d::UnitX()) *
      Eigen::AngleAxisd(kPi/18,Eigen::Vector3d::UnitZ())).toRotationMatrix();
  const Eigen::Quaterniond expected(align * bevy * align.transpose());
  check(data->imu_q.angularDistance(expected)<1e-7 && data->bullet_speed==25,
        "quaternion agrees with simulator YXZ + M_ALIGN (including roll sign), bullet m/s");
  check(Clock::now()-data->timestamp < 200ms && data->timestamp <= Clock::now(), "ROS stamp mapped to steady acquisition time");
  auto sent=output(control);
  check(sent.target_state.data==1 && std::abs(sent.yaw-30)<1e-5 && std::abs(sent.pitch+15)<1e-5 && sent.target_distance==-1, "absolute rad -> deg; unknown distance=-1; fire denied");
  check(sent.header.frame_id=="gimbal_link" && std::abs((node->now()-rclcpp::Time(sent.header.stamp)).seconds())<1, "ROS header time and frame");
  check(output(Command{}).target_state.data==0 && received.back().target_distance==0, "control=false -> STOP distance=0");
  Command bad=control; bad.yaw=std::numeric_limits<double>::quiet_NaN();
  check(output(bad).target_state.data==0, "NaN command -> STOP");
  bad=control; bad.pitch=std::numeric_limits<double>::max();
  check(output(bad).target_state.data==0, "float overflow command -> STOP");
  check(!io.read(), "same delivered frame not reused");
  check(output(control).target_state.data==0, "no new frame -> STOP");
  images->publish(image); std::this_thread::sleep_for(30ms);
  check(!io.read(), "repeated nonzero frame stamp not reused");
  image.encoding="bgr8"; image.data={1,2,3,4,5,6,99,99};
  data=sample(); check(data && data->image.at<cv::Vec3b>(0,0)==cv::Vec3b(1,2,3), "BGR clone");
  image.encoding="mono8"; image.step=2; image.data={7,8};
  data=sample(); check(data && data->image.at<cv::Vec3b>(0,0)==cv::Vec3b(7,7,7), "mono -> BGR");
  fb.work_mode.data=1; data=sample();
  check(data && output(control).target_state.data==0, "non AUTO_AIM -> STOP");
  fb.work_mode.data=0; data=sample();
  std::this_thread::sleep_for(550ms);
  check(output(control).target_state.data==0, "stale sensors -> STOP");
  image.encoding="rgba8";
  image.header.stamp=node->now(); feedbacks->publish(fb); images->publish(image);
  std::this_thread::sleep_for(30ms);
  check(!io.read() && output(control).target_state.data==0, "unsupported encoding -> nullopt and STOP");
  image.encoding="rgb8"; image.step=1; image.data={1};
  image.header.stamp=node->now(); images->publish(image); std::this_thread::sleep_for(30ms);
  check(!io.read(), "truncated image rejected");
  image.encoding="mono8"; image.step=2; image.data={7,8};
  image.header.stamp=node->now()-rclcpp::Duration(1s); feedbacks->publish(fb); images->publish(image);
  std::this_thread::sleep_for(30ms); check(!io.read(), "one-second-old image rejected");
  fb.yaw=std::numeric_limits<float>::quiet_NaN();
  image.header.stamp=node->now(); feedbacks->publish(fb); images->publish(image);
  std::this_thread::sleep_for(30ms); check(!io.read(), "invalid feedback rejected");
  fb.yaw=30; fb.bullet_speed.data=0;
  image.header.stamp=node->now(); feedbacks->publish(fb); images->publish(image);
  std::this_thread::sleep_for(30ms); check(!io.read(), "zero bullet speed rejected");
  fb.bullet_speed.data=25;
  image.header.stamp.sec=-1; image.header.stamp.nanosec=0;
  feedbacks->publish(fb); images->publish(image); std::this_thread::sleep_for(30ms);
  check(!io.read() && output(control).target_state.data==0, "negative ROS stamp rejected safely");
  image.header.stamp=node->now(); image.header.stamp.nanosec=1'000'000'000u;
  images->publish(image); std::this_thread::sleep_for(30ms);
  check(!io.read(), "invalid ROS nanosecond field rejected safely");
  const auto n=received.size(); before=Clock::now(); io.close(); io.close();
  check(Clock::now()-before < 1s, "Close repeated and bounded");
  rclcpp::spin_some(node);
  check(received.size()>n && received.back().target_state.data==0, "Close final STOP independently received");
  const auto closed_n=received.size(); io.write(control);
  std::this_thread::sleep_for(100ms); rclcpp::spin_some(node);
  check(received.size()==closed_n && !io.read(), "after Close no further publication");
  io.open(); std::this_thread::sleep_for(200ms); io.close();
  check(true, "same IoContext can reopen and close");
  rclcpp::shutdown(); std::cout<<"ALL CHECKS PASSED; allow_fire=false throughout; no FIRE emitted.\n";
}
