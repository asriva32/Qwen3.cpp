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

add_library(qwen3_core STATIC
    src/backend/layers/layers.cpp
    src/backend/model/model.cpp
    src/backend/sampler/sampler.cpp
    src/backend/tokenizer/tokenizer.cpp
    src/backend/loader.cpp
    src/backend/inference/inference.cpp
)
if(QWEN3_ENABLE_CUDA)
    target_sources(qwen3_core PRIVATE src/backend/inference/infer.cu)
    set_target_properties(qwen3_core PROPERTIES
        CUDA_STANDARD 23
        CUDA_STANDARD_REQUIRED ON
    )
else()
    target_sources(qwen3_core PRIVATE src/backend/inference/infer_stub.cpp)
endif()
target_include_directories(qwen3_core
    PUBLIC
        "${PROJECT_SOURCE_DIR}/include"
)
target_link_libraries(qwen3_core
    PUBLIC
        OpenMP::OpenMP_CXX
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

add_executable(qwen3 src/main.cpp)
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

    # Token IDs compared with the Hugging Face tokenizer on a committed corpus.
    add_executable(qwen3_tokenizer_tests tests/test_tokenizer.cpp)
    target_link_libraries(qwen3_tokenizer_tests PRIVATE qwen3_core)
    foreach(corpus added_tokens normalized_tokens unicode normalized_unicode)
        add_test(NAME qwen3_tokenizer_${corpus}
            COMMAND qwen3_tokenizer_tests
                    "${PROJECT_SOURCE_DIR}/tests/tokenizer/${corpus}.qwen3model"
                    "${PROJECT_SOURCE_DIR}/tests/tokenizer/${corpus}.txt")
    endforeach()
    add_test(NAME qwen3_tokenizer_unsupported_options
        COMMAND qwen3_tokenizer_tests --unsupported-options
                "${PROJECT_SOURCE_DIR}/tests/tokenizer/normalized_tokens.qwen3model"
                "${CMAKE_CURRENT_BINARY_DIR}/unsupported_option.qwen3model")

    add_test(NAME qwen3_cli_context_limit
        COMMAND ${CMAKE_COMMAND} -DQWEN3=$<TARGET_FILE:qwen3>
                -DMODEL=${PROJECT_SOURCE_DIR}/tests/parity/tiny.qwen3model
                -P ${PROJECT_SOURCE_DIR}/tests/cli_context_limit.cmake)

    # convert.py's config handling. Standard library only.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME qwen3_convert_tests
            COMMAND Python3::Interpreter -B
                    "${PROJECT_SOURCE_DIR}/tests/test_convert.py")
    else()
        message(STATUS "Python 3 not found; convert.py tests are not registered")
    endif()

    # Model-level parity against committed reference logits. The CUDA entry is
    # always registered so that a run without CUDA shows up as skipped.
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

    if(QWEN3_ENABLE_CUDA)
        add_executable(qwen3_kernel_tests tests/test_kernels.cu)
        set_target_properties(qwen3_kernel_tests PROPERTIES
            CUDA_STANDARD 23
            CUDA_STANDARD_REQUIRED ON
        )
        target_link_libraries(qwen3_kernel_tests PRIVATE qwen3_core)
        add_test(NAME qwen3_kernel_tests COMMAND qwen3_kernel_tests)
        set_tests_properties(qwen3_kernel_tests PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

install(TARGETS qwen3 RUNTIME DESTINATION bin)
