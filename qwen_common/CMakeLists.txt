# Pure native base (ZERO ggml / ZERO llama.cpp) — used by minimax_h3, qwen_image21, and qwen_common
add_library(qwen_base STATIC
    bpe_tokenizer.cpp
    audio_io.cpp
)
if(TARGET OminiX::aiv_kernels)
    target_link_libraries(qwen_base PUBLIC OminiX::aiv_kernels)
    target_compile_definitions(qwen_base PUBLIC OMINIX_HAS_SHARED_AIV=1)
endif()
target_include_directories(qwen_base PUBLIC . "${CMAKE_SOURCE_DIR}/third_party")
target_compile_features(qwen_base PRIVATE cxx_std_17)

# GGUF/ggml helper layer — ONLY linked by qwen_asr and qwen_tts
if(TARGET ggml)
    add_library(qwen_common STATIC
        utils.cpp
        model_loader.cpp
        ctx_manager.cpp
        build_graph.cpp
    )
    target_link_libraries(qwen_common PUBLIC qwen_base ggml)
    target_include_directories(qwen_common PUBLIC . "${CMAKE_SOURCE_DIR}/third_party")
    target_compile_features(qwen_common PRIVATE cxx_std_17)
endif()
