# Qwen3-TTS Voice Clone Implementation

find_package(Threads REQUIRED)
find_package(OpenMP)

set(TARGET qwen_tts)
set(SRC_FILES
    main.cpp
    qwen_tts.cpp
    talker.cpp
    tts_transformer.cpp
    speaker_encoder.cpp
    speech_tokenizer_encoder.cpp
    speech_tokenizer_decoder.cpp
    model_defs.cpp
    stft.cpp
)

# Native CP CANN engine: optional, enabled on Ascend where CANN headers exist.
# Supports both CANN 9.x (ASCEND_HOME_PATH) and CANN 8.x (ASCEND_TOOLKIT_HOME).
set(QWEN_CANN_HOME "")
if(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include/acl/acl.h")
    set(QWEN_CANN_HOME "$ENV{ASCEND_HOME_PATH}")
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}/aarch64-linux/include/acl/acl.h")
    set(QWEN_CANN_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
endif()
option(QWEN_TTS_CP_CANN "Build native CP CANN engine (Ascend only)" OFF)
if(NOT "${QWEN_CANN_HOME}" STREQUAL "")
    set(QWEN_TTS_CP_CANN ON CACHE BOOL "" FORCE)
endif()
if(QWEN_TTS_CP_CANN)
    list(APPEND SRC_FILES
        cp_cann_engine.cpp
        cp_cann_engine_v2.cpp
        cp_cann_symbols.cpp
        talker_cann_engine.cpp
        talker_cann_engine_v2.cpp
        speech_tokenizer_decoder_cann.cpp
        ../qwen_common/ascend_kernels/qwen_aiv_runtime.cpp
    )
    message(STATUS "qwen_tts: CP CANN engine ENABLED (+ native Talker + CANN 9.3 AIV V2 from ${QWEN_CANN_HOME})")
endif()

# -----------------------------------------------------------------------------
# Path C W4.1: AscendC custom kernels.
#
# The fused_attn_sublayer kernel collapses the CP transformer's attention
# sublayer (12 aclnn ops) into a single AscendC dispatch. Built into a
# STATIC library via the ascendc_library() cmake macro from the CANN
# toolkit. The library is named `qwen_tts_ascendc_kernels`; downstream
# targets (qwen_tts executable, qwen_tts_api shared lib, and the offline
# 4.1.2 diff harness) link it as an internal dep.
#
# Gated on QWEN_TTS_CP_CANN — the kernels are only useful when the CP
# CANN engine is also built. Default off when ASCEND_TOOLKIT_HOME is
# absent (macOS / non-Ascend hosts); default on when we're on an Ascend
# host. Source file lives at tools/qwen_tts/ascendc/.
# -----------------------------------------------------------------------------
option(QWEN_TTS_ASCENDC "Build AscendC custom kernels (W4.1)" OFF)
if(QWEN_TTS_CP_CANN
   AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake"
   AND EXISTS "$ENV{ASCEND_TOOLKIT_HOME}/compiler/ccec_compiler/bin/ccec")
    set(QWEN_TTS_ASCENDC ON CACHE BOOL "" FORCE)
endif()
if(QWEN_TTS_ASCENDC)
    set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_TOOLKIT_HOME})
    set(SOC_VERSION Ascend910B4)
    set(RUN_MODE npu)
    include(${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
    ascendc_library(qwen_tts_ascendc_kernels STATIC
        ${CMAKE_CURRENT_SOURCE_DIR}/ascendc/fused_attn_sublayer.cpp)
    message(STATUS "qwen_tts: AscendC kernels ENABLED (W4.1 fused_attn_sublayer)")
endif()

# Native-only Ascend CANN build — ZERO llama.cpp (libllama / llama.h) dependency!
# kissfft library for STFT computation
set(KISSFFT_DIR ${CMAKE_SOURCE_DIR}/third_party/kissfft)
set(KISSFFT_SRC
    ${KISSFFT_DIR}/kiss_fft.c
    ${KISSFFT_DIR}/kiss_fftr.c
)
list(APPEND SRC_FILES ${KISSFFT_SRC})

add_executable(${TARGET} ${SRC_FILES})

# Base deps: pure ggml + qwen_common (ZERO llama.cpp / libllama / llama.h).
target_link_libraries     (${TARGET} PUBLIC ggml qwen_common)

# Native CP CANN engine: implemented via dlopen/dlsym at runtime to sidestep
# CANN stub-lib circular deps. We only need libdl + the toolkit headers.
target_link_libraries     (${TARGET} PRIVATE Threads::Threads)
if(QWEN_TTS_CP_CANN)
    target_link_libraries(${TARGET} PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(${TARGET} PRIVATE QWEN_TTS_HAS_CP_CANN=1)
    target_include_directories(${TARGET} PRIVATE
        ${QWEN_CANN_HOME}/aarch64-linux/include
        ${QWEN_CANN_HOME}/include)
endif()
if(QWEN_TTS_ASCENDC)
    # Static link with the AscendC library + the auto-generated host stub
    # header (exposes `aclrtlaunch_fused_attn_sublayer`). The runtime
    # static libs come in via the ascendc.cmake's add_link_deps.
    target_link_libraries(${TARGET} PRIVATE qwen_tts_ascendc_kernels)
    target_include_directories(${TARGET} PRIVATE
        ${CMAKE_BINARY_DIR}/auto_gen/qwen_tts_ascendc_kernels
        ${CMAKE_BINARY_DIR}/include/qwen_tts_ascendc_kernels)
    target_compile_definitions(${TARGET} PRIVATE QWEN_TTS_HAS_ASCENDC=1)
endif()
target_include_directories(${TARGET} PUBLIC  .)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party ${KISSFFT_DIR}
    $ENV{ASCEND_TOOLKIT_HOME}/include)
target_compile_features   (${TARGET} PRIVATE cxx_std_17)

# Enable NEON F16 intrinsics for ARM
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(${TARGET} PRIVATE -march=armv8.2-a+fp16)
endif()

# OpenMP for parallel CP matvec
if(OpenMP_CXX_FOUND)
    target_link_libraries(${TARGET} PRIVATE OpenMP::OpenMP_CXX)
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties     (${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

set_target_properties(${TARGET} PROPERTIES OUTPUT_NAME ${TARGET})
install(TARGETS ${TARGET} RUNTIME)
target_link_libraries  (${TARGET} PRIVATE Threads::Threads)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# =============================================================================
# qwen_tts_api — Shared library exposing the C ABI in qwen_tts_api.h.
#
# Built for OminiX-API FFI (Ascend API Bridge Contract §5 B1). Links the SAME
# internals as the qwen_tts executable (BPETokenizer, TalkerLLM, SpeechTokenizer
# encoder/decoder, SpeakerEncoder, ggml, ggml-cann, kissfft) but exposes ONLY
# the 14 qwen_tts_* C symbols via a linker version script to prevent ggml /
# ggml-cann symbol pollution in downstream binaries (risk register §7).
#
# Does NOT include main.cpp / qwen_tts.cpp (CLI entry points) or the llama.cpp
# fallback path — the library is a pure compute surface. The native CP-CANN
# Talker engine (cp_cann_engine.cpp, cp_cann_symbols.cpp, talker_cann_engine.cpp)
# is included when QWEN_TTS_CP_CANN is ON so Ascend clients get the same
# native-Talker path the executable uses.
# =============================================================================
set(API_TARGET qwen_tts_api)
set(API_SRC_FILES
    qwen_tts_api.cpp
    qwen_tts.cpp                     # B5: QwenTTS::generate* used by qwen_tts_synthesize
    talker.cpp
    tts_transformer.cpp
    speaker_encoder.cpp
    speech_tokenizer_encoder.cpp
    speech_tokenizer_decoder.cpp
    model_defs.cpp
    stft.cpp
    ${KISSFFT_SRC}
)
if(QWEN_TTS_CP_CANN)
    list(APPEND API_SRC_FILES
        cp_cann_engine.cpp
        cp_cann_engine_v2.cpp
        speech_tokenizer_decoder_cann.cpp
        cp_cann_symbols.cpp
        talker_cann_engine.cpp
        talker_cann_engine_v2.cpp
        ../qwen_common/ascend_kernels/qwen_aiv_runtime.cpp
    )
endif()

add_library(${API_TARGET} SHARED ${API_SRC_FILES})

# qwen_common is a STATIC dep and is linked into a SHARED lib here, so its
# object files must be PIC. qwen_common's own CMakeLists doesn't set PIC
# (its only other consumer is the qwen_tts executable, which doesn't need
# it). We flip the flag on the existing target from here — this touches
# build flags, not source code in tools/qwen_common/.
set_property(TARGET qwen_common PROPERTY POSITION_INDEPENDENT_CODE ON)

target_link_libraries     (${API_TARGET} PUBLIC ggml qwen_common)
target_link_libraries     (${API_TARGET} PRIVATE Threads::Threads)
target_include_directories(${API_TARGET} PUBLIC  .)
target_include_directories(${API_TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party ${KISSFFT_DIR}
    $ENV{ASCEND_TOOLKIT_HOME}/include)
target_compile_features   (${API_TARGET} PRIVATE cxx_std_17)
set_target_properties     (${API_TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(QWEN_TTS_CP_CANN)
    target_link_libraries(${API_TARGET} PRIVATE ${CMAKE_DL_LIBS})
    target_compile_definitions(${API_TARGET} PRIVATE QWEN_TTS_HAS_CP_CANN=1)
    target_include_directories(${API_TARGET} PRIVATE
        ${QWEN_CANN_HOME}/aarch64-linux/include
        ${QWEN_CANN_HOME}/include)
endif()
if(QWEN_TTS_ASCENDC)
    target_link_libraries(${API_TARGET} PRIVATE qwen_tts_ascendc_kernels)
    target_include_directories(${API_TARGET} PRIVATE
        ${CMAKE_BINARY_DIR}/auto_gen/qwen_tts_ascendc_kernels
        ${CMAKE_BINARY_DIR}/include/qwen_tts_ascendc_kernels)
    target_compile_definitions(${API_TARGET} PRIVATE QWEN_TTS_HAS_ASCENDC=1)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(${API_TARGET} PRIVATE -march=armv8.2-a+fp16)
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(${API_TARGET} PRIVATE OpenMP::OpenMP_CXX)
endif()

# SONAME versioning: libqwen_tts_api.so.1.1.0 with .so.1 and .so symlinks.
# Bumped MINOR (1.0.0 -> 1.1.0) for B5's additive qwen_tts_synthesize +
# qwen_tts_pcm_free exports. SOVERSION stays at 1 — existing consumers
# linked against the 14-symbol ABI resolve cleanly against this build.
set_target_properties(${API_TARGET} PROPERTIES
    OUTPUT_NAME qwen_tts_api
    VERSION     1.1.0
    SOVERSION   1
)

# Hide every symbol that isn't in the version script. Prevents ggml/ggml-cann
# internals from leaking into consumer binaries.
set(API_VERSION_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/qwen_tts_api.version")
if(UNIX AND NOT APPLE AND EXISTS "${API_VERSION_SCRIPT}")
    target_link_options(${API_TARGET} PRIVATE
        "-Wl,--version-script=${API_VERSION_SCRIPT}"
        "-Wl,--no-undefined")
    set_property(TARGET ${API_TARGET} APPEND PROPERTY
        LINK_DEPENDS "${API_VERSION_SCRIPT}")
    # NOTE: We deliberately do NOT use -fvisibility=hidden at compile time.
    # The version script's `local: *;` already suppresses every non-API symbol
    # at link time, including symbols from static-linked qwen_common / kissfft.
    # Adding -fvisibility=hidden would hide the extern "C" qwen_tts_* symbols
    # as well (they have no __attribute__((visibility("default"))) annotation),
    # leaving nothing for the version script to export.
endif()

# Install library to lib/, public header to include/.
install(TARGETS ${API_TARGET}
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin)
install(FILES qwen_tts_api.h DESTINATION include)

# Test: Speech Tokenizer Encoder (zero llama.cpp)
set(TEST_ENCODER_SRC
    test_encoder.cpp
    speech_tokenizer_encoder.cpp
    model_defs.cpp
)
add_executable(test_encoder ${TEST_ENCODER_SRC})
target_link_libraries     (test_encoder PUBLIC ggml qwen_common)
target_link_libraries     (test_encoder PRIVATE Threads::Threads)
target_include_directories(test_encoder PUBLIC  .)
target_include_directories(test_encoder PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
target_compile_features   (test_encoder PRIVATE cxx_std_17)

# Test: BPE Tokenizer
add_executable(test_tokenizer test_tokenizer.cpp)
target_link_libraries     (test_tokenizer PRIVATE Threads::Threads qwen_common)
target_include_directories(test_tokenizer PRIVATE . ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party)
target_compile_features   (test_tokenizer PRIVATE cxx_std_17)

# Test: native TalkerCannEngine (Ascend only, zero llama.cpp).
if(QWEN_TTS_CP_CANN)
    add_executable(test_talker_native
        test_talker_native.cpp
        talker_cann_engine.cpp
        talker_cann_engine_v2.cpp
        ../qwen_common/ascend_kernels/qwen_aiv_runtime.cpp
        cp_cann_symbols.cpp
        model_defs.cpp
    )
    target_link_libraries     (test_talker_native PUBLIC ggml qwen_common)
    target_link_libraries     (test_talker_native PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    target_include_directories(test_talker_native PUBLIC  .)
    target_include_directories(test_talker_native PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party
        ${QWEN_CANN_HOME}/aarch64-linux/include
        ${QWEN_CANN_HOME}/include)
    target_compile_definitions(test_talker_native PRIVATE QWEN_TTS_HAS_CP_CANN=1)
    target_compile_features   (test_talker_native PRIVATE cxx_std_17)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_compile_options(test_talker_native PRIVATE -march=armv8.2-a+fp16)
    endif()

    add_executable(test_prefill_diff
        test_prefill_diff.cpp
        talker_cann_engine.cpp
        talker_cann_engine_v2.cpp
        ../qwen_common/ascend_kernels/qwen_aiv_runtime.cpp
        cp_cann_symbols.cpp
        model_defs.cpp
    )
    target_link_libraries     (test_prefill_diff PUBLIC ggml qwen_common)
    target_link_libraries     (test_prefill_diff PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    target_include_directories(test_prefill_diff PUBLIC  .)
    target_include_directories(test_prefill_diff PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party
        ${QWEN_CANN_HOME}/aarch64-linux/include
        ${QWEN_CANN_HOME}/include)
    target_compile_definitions(test_prefill_diff PRIVATE QWEN_TTS_HAS_CP_CANN=1)
    target_compile_features   (test_prefill_diff PRIVATE cxx_std_17)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_compile_options(test_prefill_diff PRIVATE -march=armv8.2-a+fp16)
    endif()

    if(QWEN_TTS_ASCENDC)
        add_executable(test_fused_attn_diff
            ascendc/test_fused_attn_diff.cpp
            cp_cann_symbols.cpp
        )
        target_link_libraries     (test_fused_attn_diff PUBLIC ggml qwen_common)
        target_link_libraries     (test_fused_attn_diff PRIVATE Threads::Threads
                                                                 ${CMAKE_DL_LIBS}
                                                                 qwen_tts_ascendc_kernels)
        target_include_directories(test_fused_attn_diff PUBLIC  .)
        target_include_directories(test_fused_attn_diff PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party
            ${QWEN_CANN_HOME}/aarch64-linux/include
            ${QWEN_CANN_HOME}/include
            ${CMAKE_BINARY_DIR}/include/qwen_tts_ascendc_kernels)
        target_compile_definitions(test_fused_attn_diff PRIVATE QWEN_TTS_HAS_CP_CANN=1
                                                                 QWEN_TTS_HAS_ASCENDC=1)
        target_compile_features   (test_fused_attn_diff PRIVATE cxx_std_17)
        set_target_properties     (test_fused_attn_diff PROPERTIES
                                    POSITION_INDEPENDENT_CODE ON)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            target_compile_options(test_fused_attn_diff PRIVATE -march=armv8.2-a+fp16)
        endif()
    endif()

    add_executable(test_mm_diff
        test_mm_diff.cpp
        cp_cann_symbols.cpp
    )
    target_link_libraries     (test_mm_diff PUBLIC ggml qwen_common)
    target_link_libraries     (test_mm_diff PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    target_include_directories(test_mm_diff PUBLIC  .)
    target_include_directories(test_mm_diff PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party
        ${QWEN_CANN_HOME}/aarch64-linux/include
        ${QWEN_CANN_HOME}/include)
    target_compile_definitions(test_mm_diff PRIVATE QWEN_TTS_HAS_CP_CANN=1)
    target_compile_features   (test_mm_diff PRIVATE cxx_std_17)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        target_compile_options(test_mm_diff PRIVATE -march=armv8.2-a+fp16)
    endif()

    option(QWEN_TTS_ACLGRAPH_SMOKE "Build G1 aclGraph capture/replay smoke test" OFF)
    if(QWEN_TTS_ACLGRAPH_SMOKE)
        add_executable(test_aclgraph_smoke
            test_aclgraph_smoke.cpp
            cp_cann_symbols.cpp
        )
        target_link_libraries     (test_aclgraph_smoke PUBLIC ggml qwen_common)
        target_link_libraries     (test_aclgraph_smoke PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
        target_include_directories(test_aclgraph_smoke PUBLIC  .)
        target_include_directories(test_aclgraph_smoke PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/third_party
            ${QWEN_CANN_HOME}/aarch64-linux/include
            ${QWEN_CANN_HOME}/include)
        target_compile_definitions(test_aclgraph_smoke PRIVATE QWEN_TTS_HAS_CP_CANN=1
                                                                TALKER_CP_ACLGRAPH_SMOKE=1)
        target_compile_features   (test_aclgraph_smoke PRIVATE cxx_std_17)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            target_compile_options(test_aclgraph_smoke PRIVATE -march=armv8.2-a+fp16)
        endif()
        message(STATUS "qwen_tts: G1 aclGraph smoke harness ENABLED")
    endif()
endif()
