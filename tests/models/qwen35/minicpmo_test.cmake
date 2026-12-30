# End-to-end on the optional MiniCPM-o 5.5 weights. No other language model or server.
if("$ENV{BASALT_MINICPM_PACK}" STREQUAL "" OR "$ENV{BASALT_MINICPM_MEDIA}" STREQUAL "")
  message("SKIP MiniCPM-o test needs BASALT_MINICPM_PACK and BASALT_MINICPM_MEDIA")
  return()
endif()

function(turn expected wav)
  execute_process(COMMAND "${EXE}" --model "$ENV{BASALT_MINICPM_PACK}" --media-dir "$ENV{BASALT_MINICPM_MEDIA}"
                  --max-new 48 --speak "${wav}" ${ARGN}
                  OUTPUT_VARIABLE reply ERROR_VARIABLE log RESULT_VARIABLE result)
  if(NOT result EQUAL 0 OR NOT reply MATCHES "MiniCPM-o: [^\r\n]*${expected}")
    message(FATAL_ERROR "Unexpected reply or exit status ${result}\n${reply}\n${log}")
  endif()
  file(READ "${wav}" header LIMIT 44 HEX)
  file(SIZE "${wav}" bytes)
  # RIFF WAVE, PCM, mono, 24000 Hz, 16 bits.
  if(NOT header MATCHES "^52494646........57415645666d74201000000001000100c05d000080bb00000200100064617461" OR bytes LESS 4800)
    message(FATAL_ERROR "Invalid or short speech file ${wav}")
  endif()
endfunction()

string(RANDOM stamp)
set(question "${CMAKE_CURRENT_BINARY_DIR}/question-${stamp}.wav")
set(answer "${CMAKE_CURRENT_BINARY_DIR}/answer-${stamp}.wav")
turn("up arrow" "${question}" --prompt "Reply in English with exactly these words: What floor is shown on the digital display next to the up arrow?")
# The next session only receives the spoken question and the photograph.
turn("(16|[Ss]ixteen)" "${answer}" --audio "${question}" --image "${IMAGE}")
file(REMOVE "${question}" "${answer}")
