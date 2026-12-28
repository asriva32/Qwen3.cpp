cmake_minimum_required(VERSION 3.20)

project(Qwen3Cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
option(QWEN3_NATIVE_ARCH "Optimize for the build machine's CPU" OFF)
option(QWEN3_ENABLE_CUDA "Build the CUDA inference backend" ON)

if(QWEN3_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 75 80 89)
        endif()
        enable_language(CUDA)
    else()
        message(WARNING
            "QWEN3_ENABLE_CUDA is ON, but no CUDA compiler was found; "
            "building the CPU-only backend"
        )
        set(QWEN3_ENABLE_CUDA OFF)
    endif()
endif()

# CUDA 13.3 supports C++23, but CMake 4.2's NVIDIA compiler table only
# advertises standards through C++20.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
   CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.3)
    set(CMAKE_CUDA23_STANDARD_COMPILE_OPTION "-std=c++23")
    set(CMAKE_CUDA23_EXTENSION_COMPILE_OPTION "-std=c++23")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)

find_program(QWEN3_CARGO cargo HINTS "$ENV{CARGO_HOME}/bin" "$ENV{HOME}/.cargo/bin")
if(NOT QWEN3_CARGO)
    message(FATAL_ERROR
        "cargo was not found. Qwen3.cpp needs a Rust toolchain to build its "
        "tokenizer (tokenizer_ffi/): install one from https://rustup.rs, or set "
        "QWEN3_CARGO to the cargo executable."
    )
endif()
option(QWEN3_CARGO_OFFLINE "Build tokenizer_ffi with cargo --offline" OFF)
set(QWEN3_FFI_DIR "${PROJECT_SOURCE_DIR}/tokenizer_ffi")
set(QWEN3_FFI_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/tokenizer_ffi")
set(QWEN3_FFI_LIB "${QWEN3_FFI_TARGET_DIR}/release/libqwen3_tokenizer_ffi.a")
set(QWEN3_CARGO_FLAGS --release --locked)
if(QWEN3_CARGO_OFFLINE)
    list(APPEND QWEN3_CARGO_FLAGS --offline)
endif()
add_custom_command(
    OUTPUT "${QWEN3_FFI_LIB}"
    COMMAND ${CMAKE_COMMAND} -E env "CARGO_TARGET_DIR=${QWEN3_FFI_TARGET_DIR}"
            "${QWEN3_CARGO}" build ${QWEN3_CARGO_FLAGS}
            --manifest-path "${QWEN3_FFI_DIR}/Cargo.toml"
    # Picks up tokenizer_ffi/.cargo/config.toml (vendored crates).
    WORKING_DIRECTORY "${QWEN3_FFI_DIR}"
    DEPENDS "${QWEN3_FFI_DIR}/Cargo.toml" "${QWEN3_FFI_DIR}/Cargo.lock"
            "${QWEN3_FFI_DIR}/src/lib.rs"
    COMMENT "Building tokenizer_ffi (Rust) with cargo"
    VERBATIM
)
add_custom_target(qwen3_tokenizer_ffi_build DEPENDS "${QWEN3_FFI_LIB}")
add_library(qwen3_tokenizer_ffi STATIC IMPORTED)
set_target_properties(qwen3_tokenizer_ffi PROPERTIES
    IMPORTED_LOCATION "${QWEN3_FFI_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${QWEN3_FFI_DIR}/include"
    # From `cargo rustc -- --print native-static-libs`.
    INTERFACE_LINK_LIBRARIES "Threads::Threads;${CMAKE_DL_LIBS};m;rt;util;gcc_s"
)
add_dependencies(qwen3_tokenizer_ffi qwen3_tokenizer_ffi_build)

add_library(qwen3_core STATIC
    src/backend/backend.cpp
    src/backend/cpu/cpu_backend.cpp
    src/backend/cpu/kernels.cpp
    src/backend/profiling_backend.cpp
    src/format/config.cpp
    src/format/model_file.cpp
    src/format/tokenizer_data.cpp
    src/model/block.cpp
    src/model/model.cpp
    src/model/sampler.cpp
    src/tokenizer/tokenizer.cpp
)
if(QWEN3_ENABLE_CUDA)
    target_sources(qwen3_core PRIVATE
        src/backend/cuda/cuda_backend.cpp
        src/backend/cuda/kernels.cu
    )
    set_target_properties(qwen3_core PROPERTIES
        CUDA_STANDARD 23
        CUDA_STANDARD_REQUIRED ON
    )
    target_compile_options(qwen3_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>)
endif()
target_include_directories(qwen3_core
    PUBLIC
        "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(qwen3_core
    PUBLIC
        OpenMP::OpenMP_CXX
    PRIVATE
        qwen3_tokenizer_ffi
)
target_compile_definitions(qwen3_core
    PUBLIC QWEN3_HAS_CUDA=$<BOOL:${QWEN3_ENABLE_CUDA}>
)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(qwen3_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-mavx2;-mfma>
    )
    if(QWEN3_NATIVE_ARCH)
        target_compile_options(qwen3_core PRIVATE
            $<$<COMPILE_LANGUAGE:CXX>:-march=native>
        )
    endif()
else()
    message(FATAL_ERROR "Qwen3.cpp currently supports GCC and Clang only")
endif()

add_executable(qwen3 src/main.cpp src/cli/cpu_cores.cpp)
target_include_directories(qwen3 PRIVATE "${PROJECT_SOURCE_DIR}/src/cli")
target_link_libraries(qwen3 PRIVATE qwen3_core)

include(CTest)
if(BUILD_TESTING)
    add_executable(qwen3_tests tests/test_model.cpp)
    target_link_libraries(qwen3_tests PRIVATE qwen3_core)
    add_test(NAME qwen3_tests COMMAND qwen3_tests)

    add_executable(qwen3_validation_tests tests/test_validation.cpp)
    target_link_libraries(qwen3_validation_tests PRIVATE qwen3_core)
    add_test(NAME qwen3_validation_tests
        COMMAND qwen3_validation_tests
                "${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model")

    add_executable(qwen3_model_file_tests tests/test_model_file.cpp)
    target_link_libraries(qwen3_model_file_tests PRIVATE qwen3_core)
    add_test(NAME qwen3_model_file_tests
        COMMAND qwen3_model_file_tests
                "${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model"
                "${CMAKE_CURRENT_BINARY_DIR}/model_file_test.qwen3model")
    set_tests_properties(qwen3_model_file_tests PROPERTIES TIMEOUT 60)

    add_executable(qwen3_tokenizer_tests tests/test_tokenizer.cpp)
    target_link_libraries(qwen3_tokenizer_tests PRIVATE qwen3_core)
    foreach(corpus added_tokens normalized_tokens unicode normalized_unicode)
        add_test(NAME qwen3_tokenizer_${corpus}
            COMMAND qwen3_tokenizer_tests
                    "${PROJECT_SOURCE_DIR}/tests/tokenizer/${corpus}.qwen3model"
                    "${PROJECT_SOURCE_DIR}/tests/tokenizer/${corpus}.txt")
    endforeach()
    add_test(NAME qwen3_tokenizer_token_options
        COMMAND qwen3_tokenizer_tests --token-options
                "${PROJECT_SOURCE_DIR}/tests/tokenizer/normalized_tokens.qwen3model"
                "${CMAKE_CURRENT_BINARY_DIR}/token_option.qwen3model")

    add_executable(qwen3_profile_tests tests/test_profile.cpp)
    target_link_libraries(qwen3_profile_tests PRIVATE qwen3_core)
    add_test(NAME qwen3_profile_tests
        COMMAND qwen3_profile_tests "${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model")

    add_executable(qwen3_cpu_cores_tests tests/test_cpu_cores.cpp src/cli/cpu_cores.cpp)
    target_include_directories(qwen3_cpu_cores_tests PRIVATE "${PROJECT_SOURCE_DIR}/src/cli")
    add_test(NAME qwen3_cpu_cores_tests
        COMMAND qwen3_cpu_cores_tests "${CMAKE_CURRENT_BINARY_DIR}/cpu_cores_test")

    add_test(NAME qwen3_cli_thread_default
        COMMAND ${CMAKE_COMMAND} -DQWEN3=$<TARGET_FILE:qwen3>
                -DMODEL=${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model
                -P ${PROJECT_SOURCE_DIR}/tests/cli_thread_default.cmake)

    add_test(NAME qwen3_cli_context_limit
        COMMAND ${CMAKE_COMMAND} -DQWEN3=$<TARGET_FILE:qwen3>
                -DMODEL=${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model
                -P ${PROJECT_SOURCE_DIR}/tests/cli_context_limit.cmake)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME qwen3_convert_tests
            COMMAND Python3::Interpreter -B
                    "${PROJECT_SOURCE_DIR}/tests/test_convert.py")
    else()
        message(STATUS "Python 3 not found; convert.py tests are not registered")
    endif()

    # The CUDA entry is always registered so that it shows up as skipped.
    add_executable(qwen3_parity_tests tests/test_parity.cpp)
    target_link_libraries(qwen3_parity_tests PRIVATE qwen3_core)
    if(QWEN3_ENABLE_CUDA)
        target_sources(qwen3_parity_tests PRIVATE tests/cuda_device_count.cu)
        set_target_properties(qwen3_parity_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
    endif()
    foreach(device cpu cuda)
        add_test(NAME qwen3_parity_${device}
            COMMAND qwen3_parity_tests ${device}
                    "${PROJECT_SOURCE_DIR}/tests/parity")
        set_tests_properties(qwen3_parity_${device}
            PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(qwen3_decode_tests tests/test_decode.cpp)
    target_link_libraries(qwen3_decode_tests PRIVATE qwen3_core)
    if(QWEN3_ENABLE_CUDA)
        target_sources(qwen3_decode_tests PRIVATE tests/cuda_device_count.cu)
        set_target_properties(qwen3_decode_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
    endif()
    foreach(device cpu cuda)
        add_test(NAME qwen3_decode_${device}
            COMMAND qwen3_decode_tests ${device}
                    "${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model")
        set_tests_properties(qwen3_decode_${device}
            PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(qwen3_generate_tests tests/test_generate.cpp)
    target_link_libraries(qwen3_generate_tests PRIVATE qwen3_core)
    if(QWEN3_ENABLE_CUDA)
        target_sources(qwen3_generate_tests PRIVATE tests/cuda_device_count.cu)
        set_target_properties(qwen3_generate_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
    endif()
    foreach(device cpu cuda)
        add_test(NAME qwen3_generate_${device}
            COMMAND qwen3_generate_tests ${device}
                    "${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model")
        set_tests_properties(qwen3_generate_${device}
            PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()

    add_executable(qwen3_cuda_graph_tests tests/test_cuda_graph.cpp)
    target_link_libraries(qwen3_cuda_graph_tests PRIVATE qwen3_core)
    if(QWEN3_ENABLE_CUDA)
        target_sources(qwen3_cuda_graph_tests PRIVATE tests/cuda_device_count.cu)
        set_target_properties(qwen3_cuda_graph_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
    endif()
    add_test(NAME qwen3_cuda_graph_tests
        COMMAND qwen3_cuda_graph_tests
                "${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model")
    set_tests_properties(qwen3_cuda_graph_tests PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(qwen3_backend_tests tests/test_backend.cpp)
    target_link_libraries(qwen3_backend_tests PRIVATE qwen3_core)
    if(QWEN3_ENABLE_CUDA)
        target_sources(qwen3_backend_tests PRIVATE tests/cuda_device_count.cu)
        set_target_properties(qwen3_backend_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
    endif()
    add_test(NAME qwen3_backend_cuda COMMAND qwen3_backend_tests)
    set_tests_properties(qwen3_backend_cuda PROPERTIES SKIP_RETURN_CODE 77)

    if(QWEN3_ENABLE_CUDA)
        add_executable(qwen3_kernel_tests tests/test_kernels.cu)
        set_target_properties(qwen3_kernel_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
        target_compile_options(qwen3_kernel_tests PRIVATE --default-stream=per-thread)
        target_link_libraries(qwen3_kernel_tests PRIVATE qwen3_core)
        add_test(NAME qwen3_kernel_tests COMMAND qwen3_kernel_tests)
        set_tests_properties(qwen3_kernel_tests PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(qwen3_attention_tests tests/test_attention.cu)
        set_target_properties(qwen3_attention_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
        target_compile_options(qwen3_attention_tests PRIVATE --default-stream=per-thread)
        target_link_libraries(qwen3_attention_tests PRIVATE qwen3_core)
        add_test(NAME qwen3_attention_tests COMMAND qwen3_attention_tests)
        set_tests_properties(qwen3_attention_tests PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(qwen3_fused_tests tests/test_fused.cu)
        set_target_properties(qwen3_fused_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
        target_compile_options(qwen3_fused_tests PRIVATE --default-stream=per-thread)
        target_link_libraries(qwen3_fused_tests PRIVATE qwen3_core)
        add_test(NAME qwen3_fused_tests COMMAND qwen3_fused_tests)
        set_tests_properties(qwen3_fused_tests PROPERTIES SKIP_RETURN_CODE 77)

        add_executable(qwen3_tensor_core_tests tests/test_tensor_core.cu)
        set_target_properties(qwen3_tensor_core_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
        string(REPLACE ";" "," QWEN3_CUDA_ARCHITECTURE_LIST "${CMAKE_CUDA_ARCHITECTURES}")
        target_compile_definitions(qwen3_tensor_core_tests PRIVATE
            "QWEN3_CUDA_ARCHITECTURES=\"${QWEN3_CUDA_ARCHITECTURE_LIST}\"")
        target_compile_options(qwen3_tensor_core_tests PRIVATE --default-stream=per-thread)
        target_link_libraries(qwen3_tensor_core_tests PRIVATE qwen3_core)
        add_test(NAME qwen3_tensor_core_tests COMMAND qwen3_tensor_core_tests)
        set_tests_properties(qwen3_tensor_core_tests PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

install(TARGETS qwen3 RUNTIME DESTINATION bin)
