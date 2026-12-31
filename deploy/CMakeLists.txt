cmake_minimum_required(VERSION 3.18)
project(armor_deploy_test LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn videoio highgui)
find_package(OpenVINO REQUIRED)
find_package(Threads REQUIRED)

option(ENABLE_HIKROBOT "Enable Hikrobot MVS USB camera support" ON)

set(SOURCES
    src/dualpose_detector.cpp
    src/hikrobot_camera.cpp
    src/video_recorder.cpp
    src/main.cpp
)

add_executable(armor_deploy_test ${SOURCES})
target_include_directories(armor_deploy_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(armor_deploy_test PRIVATE
    ${OpenCV_LIBS}
    openvino::runtime
    Threads::Threads
)

if(ENABLE_HIKROBOT)
    set(MVS_DIR "/opt/MVS")
    set(HIK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/hikrobot")
    if(EXISTS "${MVS_DIR}/include/MvCameraControl.h" AND EXISTS "${MVS_DIR}/lib/64/libMvCameraControl.so")
        set(HIK_INC "${MVS_DIR}/include")
        set(HIK_LIB "${MVS_DIR}/lib/64/libMvCameraControl.so")
        set(HIK_LIB_DIR "${MVS_DIR}/lib/64")
    elseif(EXISTS "${HIK_DIR}/include/MvCameraControl.h" AND EXISTS "${HIK_DIR}/lib/amd64/libMvCameraControl.so")
        set(HIK_INC "${HIK_DIR}/include")
        set(HIK_LIB "${HIK_DIR}/lib/amd64/libMvCameraControl.so")
        set(HIK_LIB_DIR "${HIK_DIR}/lib/amd64")
    endif()
    if(DEFINED HIK_LIB)
        find_library(USB_LIB usb-1.0)
        if(USB_LIB)
            message(STATUS "Hikrobot support enabled (using ${HIK_LIB})")
            target_compile_definitions(armor_deploy_test PRIVATE HAVE_HIKROBOT=1)
            target_include_directories(armor_deploy_test PRIVATE "${HIK_INC}")
            target_link_libraries(armor_deploy_test PRIVATE
                "${HIK_LIB}"
                ${USB_LIB}
            )
            set_target_properties(armor_deploy_test PROPERTIES
                BUILD_RPATH "${HIK_LIB_DIR}"
            )
        else()
            message(WARNING "libusb-1.0 not found; building without Hikrobot support")
        endif()
    else()
        message(WARNING "Hikrobot SDK not found; building without Hikrobot support")
    endif()
endif()
