cmake_minimum_required(VERSION 3.22.1)
project(gesture_pose LANGUAGES CXX)

add_library(rknnrt SHARED IMPORTED)
set_target_properties(rknnrt PROPERTIES
        IMPORTED_LOCATION ${CMAKE_CURRENT_SOURCE_DIR}/../jniLibs/${ANDROID_ABI}/librknnrt.so)

add_library(gesture_pose SHARED pose_jni.cpp)
target_include_directories(gesture_pose PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(gesture_pose PRIVATE cxx_std_17)
target_compile_options(gesture_pose PRIVATE -O3 -ffast-math -Wall -Wextra)
target_link_libraries(gesture_pose PRIVATE rknnrt log)
