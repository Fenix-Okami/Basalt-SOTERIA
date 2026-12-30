# The language model stays in Basalt. Only the media encoders, speech decoder and vocoder use OpenBMB.
file(STRINGS "${BASALT_MINICPM_OMNI}/tools/omni/omni.h" media_init REGEX "omni_media_duplex")
if(NOT media_init)
  message(FATAL_ERROR "Apply src/models/qwen35/minicpmo/openbmb.patch to the pinned OpenBMB source first")
endif()
set(BUILD_SHARED_LIBS OFF)
set(GGML_CUDA OFF)
set(GGML_VULKAN OFF)
set(GGML_CCACHE OFF)
set(LLAMA_BUILD_COMMON ON)
set(LLAMA_BUILD_TOOLS ON)
set(LLAMA_BUILD_SERVER OFF)
set(LLAMA_BUILD_TESTS OFF)
set(LLAMA_BUILD_EXAMPLES OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_BUILD_UI OFF)
set(LLAMA_OPENSSL OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
add_subdirectory("${BASALT_MINICPM_OMNI}" openbmb EXCLUDE_FROM_ALL)
set(CMAKE_CXX_STANDARD 20)
# Basalt and OpenBMB each carry their own GGML quantization routines. Keep the two ABIs isolated.
add_library(minicpmo-media SHARED media.cpp)
set_target_properties(minicpmo-media PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON
                      RUNTIME_OUTPUT_DIRECTORY "$<1:${BASALT_BIN_DIR}>")
target_include_directories(minicpmo-media PRIVATE "${BASALT_MINICPM_OMNI}/vendor")
target_link_libraries(minicpmo-media PRIVATE omni)
if(UNIX AND NOT APPLE)
  target_link_options(minicpmo-media PRIVATE -Wl,--exclude-libs,ALL)
endif()
add_executable(basalt-minicpmo main.cpp realtime.cpp)
basalt_ship_to_bin(basalt-minicpmo)
add_custom_command(TARGET basalt-minicpmo POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${BASALT_MINICPM_OMNI}/tools/omni/assets/default_ref_audio/default_ref_audio.wav"
          "$<TARGET_FILE_DIR:basalt-minicpmo>/minicpmo-reference.wav")
target_include_directories(basalt-minicpmo PRIVATE ${_gpu_include_directories})
target_link_libraries(basalt-minicpmo PRIVATE model_qwen35 minicpmo-media ${_gpu_runtime_target})

if(BUILD_TESTING)
  set(fixture "${BASALT_MINICPM_OMNI}/tools/omni/assets/test_case/duplex_omni_test_case/duplex_omni_test_case_0000.jpg")
  basalt_gpu_test(NAME minicpmo_media_test COMMAND "${CMAKE_COMMAND}"
    "-DEXE=$<TARGET_FILE:basalt-minicpmo>" "-DIMAGE=${fixture}"
    -P "${PROJECT_SOURCE_DIR}/tests/models/qwen35/minicpmo_test.cmake")
  set_tests_properties(minicpmo_media_test PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP MiniCPM-o" TIMEOUT 600 RUN_SERIAL TRUE)
endif()
