# Qwen3-ASR Speech Recognition Implementation (100% Native Ascend CANN — ZERO llama.cpp!)

find_package(Threads REQUIRED)
find_package(OpenMP)

# kissfft library for mel spectrogram
set(KISSFFT_DIR ${CMAKE_SOURCE_DIR}/third_party/kissfft)
set(KISSFFT_SRC
    ${KISSFFT_DIR}/kiss_fft.c
    ${KISSFFT_DIR}/kiss_fftr.c
)

# Test executable for step-by-step encoder verification (zero llama.cpp)
set(TEST_ENC_TARGET test_encoder_asr)
set(TEST_ENC_SRC
    test_encoder.cpp
    audio_encoder.cpp
)

add_executable(${TEST_ENC_TARGET} ${TEST_ENC_SRC})
target_link_libraries     (${TEST_ENC_TARGET} PUBLIC ggml qwen_common)
target_link_libraries     (${TEST_ENC_TARGET} PRIVATE Threads::Threads)
target_include_directories(${TEST_ENC_TARGET} PUBLIC  .)
target_include_directories(${TEST_ENC_TARGET} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
target_compile_features   (${TEST_ENC_TARGET} PRIVATE cxx_std_17)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(${TEST_ENC_TARGET} PRIVATE -march=armv8.2-a+fp16)
endif()

# Minimal conv2d test (zero llama.cpp)
set(TEST_CONV_TARGET test_conv2d_minimal)
set(TEST_CONV_SRC
    test_conv2d_minimal.cpp
)
add_executable(${TEST_CONV_TARGET} ${TEST_CONV_SRC})
target_link_libraries     (${TEST_CONV_TARGET} PUBLIC ggml qwen_common)
target_link_libraries     (${TEST_CONV_TARGET} PRIVATE Threads::Threads)
target_include_directories(${TEST_CONV_TARGET} PUBLIC  .)
target_include_directories(${TEST_CONV_TARGET} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
target_compile_features   (${TEST_CONV_TARGET} PRIVATE cxx_std_17)

# =============================================================================
# qwen_asr, qwen_asr_native & libqwen_asr_api — 100% native CANN Qwen3-ASR.
# ZERO llama.cpp (no llama.h, no libllama).
# Supports both CANN 9.x (ASCEND_HOME_PATH) and CANN 8.x (ASCEND_TOOLKIT_HOME).
# =============================================================================
set(QWEN_ASR_CANN_HOME "")
if(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include/acl/acl.h")
    set(QWEN_ASR_CANN_HOME "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include/acl/acl.h")
    set(QWEN_ASR_CANN_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
endif()

if(NOT "${QWEN_ASR_CANN_HOME}" STREQUAL "")
    set(ASR_NATIVE_COMMON_SRC
        native/asr_text_decoder_engine.cpp
        native/audio_encoder_cann.cpp
        audio_encoder.cpp
        mel_spectrogram.cpp
        ../qwen_tts/talker_cann_engine.cpp
        ../qwen_tts/talker_cann_engine_v2.cpp
        ../qwen_tts/cp_cann_symbols.cpp
        ../qwen_common/ascend_kernels/qwen_aiv_runtime.cpp
        ${KISSFFT_SRC}
    )

    foreach(_ASR_BIN qwen_asr qwen_asr_native)
        add_executable(${_ASR_BIN} native/main_native.cpp ${ASR_NATIVE_COMMON_SRC})
        target_link_libraries     (${_ASR_BIN} PUBLIC ggml qwen_common)
        target_link_libraries     (${_ASR_BIN} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        if(OpenMP_CXX_FOUND)
            target_link_libraries (${_ASR_BIN} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        target_include_directories(${_ASR_BIN} PUBLIC  .)
        target_include_directories(${_ASR_BIN} PRIVATE
            ${CMAKE_SOURCE_DIR}
            ${CMAKE_SOURCE_DIR}/third_party
            ${KISSFFT_DIR}
            ${QWEN_ASR_CANN_HOME}/include
            ${QWEN_ASR_CANN_HOME}/aarch64-linux/include)
        target_compile_features   (${_ASR_BIN} PRIVATE cxx_std_17)
        target_compile_definitions(${_ASR_BIN} PRIVATE QWEN_TTS_HAS_CP_CANN=1)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            target_compile_options(${_ASR_BIN} PRIVATE -march=armv8.2-a+fp16)
        endif()
        if(BUILD_SHARED_LIBS)
            set_target_properties(${_ASR_BIN} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        endif()
        install(TARGETS ${_ASR_BIN} RUNTIME)
    endforeach()

    # Persistent C ABI shared library for OminiX-API FFI (mirrors libqwen_tts_api.so)
    set(ASR_API_TARGET qwen_asr_api)
    add_library(${ASR_API_TARGET} SHARED qwen_asr_api.cpp ${ASR_NATIVE_COMMON_SRC})
    set_property(TARGET qwen_common PROPERTY POSITION_INDEPENDENT_CODE ON)
    target_link_libraries     (${ASR_API_TARGET} PUBLIC ggml qwen_common)
    target_link_libraries     (${ASR_API_TARGET} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    if(OpenMP_CXX_FOUND)
        target_link_libraries (${ASR_API_TARGET} PRIVATE OpenMP::OpenMP_CXX)
    endif()
    target_include_directories(${ASR_API_TARGET} PUBLIC  .)
    target_include_directories(${ASR_API_TARGET} PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/third_party
        ${KISSFFT_DIR}
        ${QWEN_ASR_CANN_HOME}/include
        ${QWEN_ASR_CANN_HOME}/aarch64-linux/include)
    target_compile_features   (${ASR_API_TARGET} PRIVATE cxx_std_17)
    target_compile_definitions(${ASR_API_TARGET} PRIVATE QWEN_TTS_HAS_CP_CANN=1)
    set_target_properties(${ASR_API_TARGET} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        OUTPUT_NAME qwen_asr_api
        VERSION     1.0.0
        SOVERSION   1)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_compile_options(${ASR_API_TARGET} PRIVATE -march=armv8.2-a+fp16)
    endif()
    set(ASR_API_VERSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/qwen_asr_api.version")
    if(UNIX AND NOT APPLE AND EXISTS "${ASR_API_VERSION_SCRIPT}")
        target_link_options(${ASR_API_TARGET} PRIVATE
            "-Wl,--version-script=${ASR_API_VERSION_SCRIPT}"
            "-Wl,--no-undefined")
        set_property(TARGET ${ASR_API_TARGET} APPEND PROPERTY
            LINK_DEPENDS "${ASR_API_VERSION_SCRIPT}")
    endif()
    install(TARGETS ${ASR_API_TARGET} LIBRARY DESTINATION lib ARCHIVE DESTINATION lib RUNTIME DESTINATION bin)
    install(FILES qwen_asr_api.h DESTINATION include)

    message(STATUS "qwen_asr: zero-llama.cpp native CANN engine + libqwen_asr_api ENABLED (${QWEN_ASR_CANN_HOME})")
else()
    message(STATUS "qwen_asr: native CANN engine disabled (ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME missing)")
endif()
