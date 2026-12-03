cmake_minimum_required(VERSION 3.30)

project(HandMotionCap VERSION 0.1.0 LANGUAGES CXX)

if(NOT WIN32 OR NOT MSVC)
    message(FATAL_ERROR "HandMotionCap currently targets Windows x64 with MSVC.")
endif()

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "HandMotionCap requires a 64-bit toolchain.")
endif()
if(CMAKE_GENERATOR_PLATFORM AND NOT CMAKE_GENERATOR_PLATFORM MATCHES "^(x64|AMD64)$")
    message(FATAL_ERROR "HandMotionCap requires the x64 generator platform.")
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc highgui videoio)
find_package(onnxruntime CONFIG REQUIRED)

add_executable(HandMotionCap
    src/AppPaths.cpp
    src/CameraCapture.cpp
    src/HandTracker.cpp
    src/LandmarkProcessor.cpp
    src/GestureClassifier.cpp
    src/main.cpp
)

target_include_directories(HandMotionCap
    PRIVATE
        "${PROJECT_SOURCE_DIR}/include"
        ${OpenCV_INCLUDE_DIRS}
)

target_compile_definitions(HandMotionCap PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_compile_options(HandMotionCap PRIVATE /std:c++latest /W4 /permissive- /Zc:__cplusplus)
target_link_libraries(HandMotionCap
    PRIVATE
        ${OpenCV_LIBS}
        onnxruntime::onnxruntime
        shell32
        ole32
)

add_custom_command(TARGET HandMotionCap POST_BUILD
    COMMAND "${CMAKE_COMMAND}"
        "-DDESTINATION=$<TARGET_FILE_DIR:HandMotionCap>"
        "-DRUNTIME_DLLS=$<JOIN:$<TARGET_RUNTIME_DLLS:HandMotionCap>,|>"
        -P "${PROJECT_SOURCE_DIR}/cmake/CopyRuntimeDlls.cmake"
    COMMAND "${CMAKE_COMMAND}" -E make_directory
        "$<TARGET_FILE_DIR:HandMotionCap>/assets/models"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
        "${PROJECT_SOURCE_DIR}/assets/models"
        "$<TARGET_FILE_DIR:HandMotionCap>/assets/models"
    VERBATIM
)

install(TARGETS HandMotionCap
    RUNTIME_DEPENDENCY_SET HandMotionCapRuntimeDependencies
    RUNTIME DESTINATION .
)
install(RUNTIME_DEPENDENCY_SET HandMotionCapRuntimeDependencies
    DESTINATION .
    PRE_EXCLUDE_REGEXES "api-ms-" "ext-ms-"
    POST_EXCLUDE_REGEXES ".*[Ww]indows[/\\\\]System32[/\\\\].*"
)
install(DIRECTORY "${PROJECT_SOURCE_DIR}/assets/models/"
    DESTINATION assets/models
    OPTIONAL
    PATTERN ".gitkeep" EXCLUDE
)
install(FILES "${PROJECT_SOURCE_DIR}/THIRD_PARTY_NOTICES.txt"
    DESTINATION .
)

include(CTest)
if(BUILD_TESTING)
    add_executable(GestureClassifierTests
        tests/GestureClassifierTests.cpp
        src/GestureClassifier.cpp
    )
    target_include_directories(GestureClassifierTests
        PRIVATE
            "${PROJECT_SOURCE_DIR}/include"
            ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(GestureClassifierTests PRIVATE onnxruntime::onnxruntime)
    target_compile_options(GestureClassifierTests PRIVATE /std:c++latest /W4 /permissive- /Zc:__cplusplus)
    add_test(NAME GestureClassifierTests COMMAND GestureClassifierTests)
endif()

set(CPACK_PACKAGE_NAME "HandMotionCap")
set(CPACK_PACKAGE_VENDOR "HandMotionCap")
set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
set(CPACK_PACKAGE_INSTALL_DIRECTORY "HandMotionCap")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "Low-latency hand landmark and gesture logger")
set(CPACK_GENERATOR "ZIP;NSIS")
set(CPACK_NSIS_DISPLAY_NAME "HandMotionCap")
set(CPACK_NSIS_ENABLE_UNINSTALL_BEFORE_INSTALL ON)
include(CPack)
