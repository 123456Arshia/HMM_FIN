set(model "${CMAKE_CURRENT_LIST_DIR}/../examples/regimes.json")
set(csv "${CMAKE_CURRENT_LIST_DIR}/../examples/observations.csv")
set(trained "${CMAKE_CURRENT_BINARY_DIR}/cli-trained.json")
set(invalid "${CMAKE_CURRENT_BINARY_DIR}/cli-invalid.csv")

function(run_cli expected_exit expected_pattern)
  execute_process(COMMAND ${ARGN} INPUT_FILE "${csv}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT status STREQUAL "${expected_exit}" OR NOT "${output}${error}" MATCHES "${expected_pattern}")
    message(FATAL_ERROR "${ARGN} returned ${status}\n${output}${error}")
  endif()
endfunction()

run_cli(0 "0,0,0,0,1,1,1,1,0,0,0,0" "${infer}" "${model}" "${csv}" viterbi)
run_cli(0 "log_likelihood=-10[.]15" "${infer}" "${model}" "${csv}" smooth)
run_cli(0 "globeeyes[.]hmm[.]features[.]v1" "${infer}" "${model}" "${csv}" online)
run_cli(0 "0[.]999849" "${stream}" "${model}")
file(REMOVE "${trained}")
# At the first iteration cap the pre-update score is -10.1513. Rescoring
# the saved model independently must agree with the reported final score.
run_cli(0 "final log_likelihood=-5[.]71409" "${train}" "${model}" "${csv}" "${trained}" 1)
run_cli(0 "log_likelihood=-5[.]71409" "${infer}" "${trained}" "${csv}" smooth)
run_cli(0 "iter 1" "${train}" "${model}" "${csv}" "${trained}" 3)
run_cli(0 "gaussian_diag" "${inspect}" "${trained}")
run_cli(0 "log_likelihood=-5[.]70" "${infer}" "${trained}" "${csv}" smooth)

run_cli(2 "max_iters" "${train}" "${model}" "${csv}" "${trained}" 3oops)
foreach(row "0,1" "1.5oops" "nan" "1e999")
  file(WRITE "${invalid}" "0\n\n${row}\n")
  run_cli(1 "line 3" "${infer}" "${model}" "${invalid}" online)
  run_cli(1 "line 3" "${train}" "${model}" "${invalid}" "${trained}")
endforeach()
file(WRITE "${invalid}" "\n")
run_cli(1 "no observations" "${infer}" "${model}" "${invalid}" online)
file(REMOVE "${trained}" "${invalid}")

# Verify the worked example's time-10 posteriors and the complete decoded path.
set(binary_model "${CMAKE_CURRENT_LIST_DIR}/../examples/persistent.json")
set(symbols "${CMAKE_CURRENT_LIST_DIR}/../examples/symbols.csv")
run_cli(0 "0[.]34066584" "${infer}" "${binary_model}" "${symbols}" online)
run_cli(0 "0[.]74128919" "${infer}" "${binary_model}" "${symbols}" smooth)
run_cli(0 "0,0,0,0,0,0,0,1,1,1,1,1,1,1,0,0,0,0,0,0,0,1,1,1" "${infer}" "${binary_model}" "${symbols}" viterbi)
