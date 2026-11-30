# det-lab 独立离线评测工程（不修改仓库 build/；只用生产代码源文件）。
#
#   cmake -S experiments/det_lab -B build-det-lab -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-det-lab --target det_replay -j4
cmake_minimum_required(VERSION 3.16)
project(det_lab_offline LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs calib3d dnn)
find_package(Eigen3 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)

set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../..)
add_executable(det_replay det_replay.cpp
  ${REPO_ROOT}/lessons/lesson03_detection.cpp
  ${REPO_ROOT}/src/lightbar_refine.cpp
  ${REPO_ROOT}/src/pose_inference.cpp
  ${REPO_ROOT}/src/hybrid_classifier.cpp)
target_include_directories(det_replay PRIVATE ${REPO_ROOT}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(det_replay PRIVATE Eigen3::Eigen yaml-cpp ${OpenCV_LIBS} Threads::Threads)
target_compile_options(det_replay PRIVATE -O2 -Wall -Wextra)
