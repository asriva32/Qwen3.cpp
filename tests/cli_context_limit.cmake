# The CLI at the context length: an exact fit succeeds; one token more keeps the
# text printed so far, prints the error on its own line without usage text and
# exits nonzero. An error before the first token (a prompt longer than the
# context, a token outside the vocabulary) prints only the error: no usage text
# and no blank line.
#
# Usage: cmake -DQWEN3=path/to/qwen3 -DMODEL=tests/parity/tiny.qwen3model -P this
set(prompt 11,48,85,25,62,2,39,76,16,53,90,30)
set(args --model "${MODEL}" --context-length 16 --greedy --no-eos)

execute_process(COMMAND "${QWEN3}" ${args} --tokens ${prompt} --max-tokens 5
    RESULT_VARIABLE result OUTPUT_VARIABLE fit_output ERROR_VARIABLE error)
if(NOT result EQUAL 0)
    message(FATAL_ERROR "Exact fit failed (${result}): ${error}")
endif()
string(REGEX MATCH "^[^\n]*" fit_text "${fit_output}")

# Runs the CLI, expecting failure with exactly this stdout and stderr.
function(expect_error name expected_output expected_error)
    execute_process(COMMAND "${QWEN3}" ${args} ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(result EQUAL 0)
        message(FATAL_ERROR "${name}: succeeded:\n${output}")
    endif()
    if(NOT output STREQUAL expected_output)
        message(FATAL_ERROR "${name}: expected stdout [${expected_output}], got [${output}]")
    endif()
    if(NOT error STREQUAL expected_error)
        message(FATAL_ERROR "${name}: expected stderr [${expected_error}], got [${error}]")
    endif()
    message(STATUS "ok ${name}: ${error}")
endfunction()

expect_error("one token past the context" "${fit_text}\n"
    "error: Generation reached the context length of 16 tokens; use a larger --context-length\n"
    --tokens ${prompt} --max-tokens 6)
expect_error("prompt longer than the context" ""
    "error: Prompt of 17 tokens exceeds the context length of 16 tokens; use a larger --context-length\n"
    --tokens ${prompt},1,2,3,4,5 --max-tokens 1)
expect_error("token outside the vocabulary" ""
    "error: Token id 97 is outside the vocabulary of 97 tokens\n"
    --tokens 11,97 --max-tokens 1)
