find_package(Threads REQUIRED)
find_package(OpenMP)

if(NOT (DEFINED ENV{ASCEND_TOOLKIT_HOME}
        AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include/acl/acl.h"))
    message(STATUS "qwen_image21: disabled (ASCEND_TOOLKIT_HOME missing)")
    return()
endif()

add_executable(qwen_image21
    main.cpp
    qimg21_aiv_runtime.cpp
    qwen3_vl_text_encoder.cpp
    qwen_image21_dit.cpp
    qwen_image21_vae.cpp
    ../qwen_tts/cp_cann_symbols.cpp
)

target_link_libraries(qwen_image21 PUBLIC qwen_base)
target_link_directories(qwen_image21 PRIVATE
    $ENV{ASCEND_TOOLKIT_HOME}/lib64
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)
target_link_libraries(qwen_image21 PRIVATE ascendcl hccl Threads::Threads ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(qwen_image21 PRIVATE OpenMP::OpenMP_CXX)
endif()

target_include_directories(qwen_image21 PRIVATE
    .
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party
    $ENV{ASCEND_TOOLKIT_HOME}/include
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include
)

target_compile_features(qwen_image21 PRIVATE cxx_std_17)
target_compile_definitions(qwen_image21 PRIVATE QWEN_TTS_HAS_CP_CANN=1)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(qwen_image21 PRIVATE -march=armv8.2-a+fp16)
endif()

install(TARGETS qwen_image21 RUNTIME)
message(STATUS "qwen_image21: Native CANN 9.3 Qwen-Image-2.1 engine ENABLED")
