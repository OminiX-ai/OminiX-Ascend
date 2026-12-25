find_package(Threads REQUIRED)
find_package(OpenMP)

if(NOT (DEFINED ENV{ASCEND_TOOLKIT_HOME}
        AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include/acl/acl.h"))
    message(STATUS "minimax_h3: disabled (ASCEND_TOOLKIT_HOME missing)")
    return()
endif()

add_executable(h3_dit_bench
    h3_dit_bench.cpp
    h3_aiv_runtime.cpp
    ../qwen_tts/cp_cann_symbols.cpp
)

target_link_libraries(h3_dit_bench PUBLIC qwen_base)
target_link_directories(h3_dit_bench PRIVATE
    $ENV{ASCEND_TOOLKIT_HOME}/lib64
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)
target_link_libraries(h3_dit_bench PRIVATE ascendcl hccl Threads::Threads ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(h3_dit_bench PRIVATE OpenMP::OpenMP_CXX)
endif()

target_include_directories(h3_dit_bench PRIVATE
    .
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party
    $ENV{ASCEND_TOOLKIT_HOME}/include
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include
)

target_compile_features(h3_dit_bench PRIVATE cxx_std_17)
target_compile_definitions(h3_dit_bench PRIVATE QWEN_TTS_HAS_CP_CANN=1)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(h3_dit_bench PRIVATE -march=armv8.2-a+fp16)
endif()

install(TARGETS h3_dit_bench RUNTIME)

add_executable(h3_audio_vae_bench
    h3_audio_vae_bench.cpp
    h3_dec_runtime.cpp
    ../qwen_tts/cp_cann_symbols.cpp
)
target_link_libraries(h3_audio_vae_bench PUBLIC qwen_base)
target_link_directories(h3_audio_vae_bench PRIVATE
    $ENV{ASCEND_TOOLKIT_HOME}/lib64
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)
target_link_libraries(h3_audio_vae_bench PRIVATE ascendcl Threads::Threads ${CMAKE_DL_LIBS})
target_include_directories(h3_audio_vae_bench PRIVATE
    .
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party
    $ENV{ASCEND_TOOLKIT_HOME}/include
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include
)
target_compile_features(h3_audio_vae_bench PRIVATE cxx_std_17)
target_compile_definitions(h3_audio_vae_bench PRIVATE QWEN_TTS_HAS_CP_CANN=1)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(h3_audio_vae_bench PRIVATE -march=armv8.2-a+fp16)
endif()
install(TARGETS h3_audio_vae_bench RUNTIME)

add_executable(h3_dwd_bench
    h3_dwd_bench.cpp
    h3_aiv_runtime.cpp
    h3_dec_runtime.cpp
    ../qwen_tts/cp_cann_symbols.cpp
)
target_link_libraries(h3_dwd_bench PUBLIC qwen_base)
target_link_directories(h3_dwd_bench PRIVATE
    $ENV{ASCEND_TOOLKIT_HOME}/lib64
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)
target_link_libraries(h3_dwd_bench PRIVATE ascendcl hccl Threads::Threads ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(h3_dwd_bench PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(h3_dwd_bench PRIVATE
    .
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party
    $ENV{ASCEND_TOOLKIT_HOME}/include
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include
)
target_compile_features(h3_dwd_bench PRIVATE cxx_std_17)
target_compile_definitions(h3_dwd_bench PRIVATE QWEN_TTS_HAS_CP_CANN=1)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(h3_dwd_bench PRIVATE -march=armv8.2-a+fp16)
endif()
install(TARGETS h3_dwd_bench RUNTIME)

add_executable(minimax_h3
    minimax_h3_e2e.cpp
    h3_aiv_runtime.cpp
    h3_dec_runtime.cpp
    ../qwen_tts/cp_cann_symbols.cpp
)
target_link_libraries(minimax_h3 PUBLIC qwen_base)
target_link_directories(minimax_h3 PRIVATE
    $ENV{ASCEND_TOOLKIT_HOME}/lib64
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/lib64
)
target_link_libraries(minimax_h3 PRIVATE ascendcl hccl Threads::Threads ${CMAKE_DL_LIBS})
if(OpenMP_CXX_FOUND)
    target_link_libraries(minimax_h3 PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(minimax_h3 PRIVATE
    .
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/third_party
    $ENV{ASCEND_TOOLKIT_HOME}/include
    $ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include
)
target_compile_features(minimax_h3 PRIVATE cxx_std_17)
target_compile_definitions(minimax_h3 PRIVATE QWEN_TTS_HAS_CP_CANN=1)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(minimax_h3 PRIVATE -march=armv8.2-a+fp16)
endif()
install(TARGETS minimax_h3 RUNTIME)

message(STATUS "minimax_h3: Native CANN 9.3 8-NPU MiniMax-H3 engine ENABLED")
