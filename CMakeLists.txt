cmake_minimum_required(VERSION 3.20)
project(Ember LANGUAGES CXX)
add_executable(ember src/main.cpp src/chat_cli.cpp src/cpu_features.cpp src/dense.cpp
    src/gguf.cpp src/mapped_file.cpp src/repack.cpp src/thread_pool.cpp src/qwen2.cpp src/qwen2_decoder.cpp
    src/qwen35.cpp src/q6k.cpp src/qwen35_ffn.cpp src/qwen35_attention.cpp
    src/qwen35_deltanet.cpp src/qwen35_decoder.cpp src/qwen35_tokenizer.cpp src/generation.cpp)
target_include_directories(ember PRIVATE include)
target_compile_features(ember PRIVATE cxx_std_20)
if(MSVC)
  target_compile_options(ember PRIVATE /W4 /permissive- /utf-8)
else()
  target_compile_options(ember PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(MINGW)
  target_link_options(ember PRIVATE -static -static-libgcc -static-libstdc++)
endif()

# Retain the original launch path for existing scripts.
add_custom_command(TARGET ember POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "$<TARGET_FILE:ember>" "$<TARGET_FILE_DIR:ember>/pocketforge${CMAKE_EXECUTABLE_SUFFIX}"
  VERBATIM)
