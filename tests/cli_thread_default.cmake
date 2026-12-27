# Usage: cmake -DQWEN3=path/to/qwen3 -DMODEL=tests/parity/tiny.qwen3model -P this
set(args --model "${MODEL}" --tokens 2,3,4 --max-tokens 1 --greedy --no-eos)

function(team_size name result_variable environment)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env --unset=OMP_NUM_THREADS --unset=OMP_PROC_BIND
                --unset=OMP_PLACES --unset=GOMP_CPU_AFFINITY OMP_DISPLAY_AFFINITY=true
                "OMP_AFFINITY_FORMAT=qwen3-omp-team %N" ${environment}
                "${QWEN3}" ${args} ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "${name}: failed (${result}): ${error}")
    endif()
    string(REGEX MATCHALL "qwen3-omp-team [0-9]+" teams "${output}${error}")
    set(size 1)
    foreach(team IN LISTS teams)
        string(REGEX REPLACE "qwen3-omp-team " "" team "${team}")
        if(team GREATER size)
            set(size ${team})
        endif()
    endforeach()
    message(STATUS "${name}: ${size} threads")
    set(${result_variable} ${size} PARENT_SCOPE)
endfunction()

team_size("default" default_threads "")
if(default_threads LESS 2)
    message(STATUS "Only one usable core; pinning cannot lower the thread count")
    return()
endif()

foreach(setting OMP_PROC_BIND=true OMP_PLACES=cores GOMP_CPU_AFFINITY=0)
    team_size("${setting}" pinned_threads "${setting}")
    if(pinned_threads LESS 2)
        message(FATAL_ERROR
            "${setting} lowered the default thread count from ${default_threads} to 1")
    endif()
endforeach()

team_size("--threads 2 with OMP_PROC_BIND=true" explicit_threads OMP_PROC_BIND=true --threads 2)
if(NOT explicit_threads EQUAL 2)
    message(FATAL_ERROR "--threads 2 with OMP_PROC_BIND=true ran ${explicit_threads} threads")
endif()
