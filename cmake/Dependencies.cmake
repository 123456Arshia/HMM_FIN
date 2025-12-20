include(FetchContent)

function(globeeyes_hmm_fetch_eigen)
  find_package(Eigen3 3.4 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    return()
  endif()

  message(STATUS "globeeyes_hmm: fetching Eigen3 headers")
  FetchContent_Declare(
    globeeyes_hmm_eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
  )
  FetchContent_GetProperties(globeeyes_hmm_eigen)
  if(NOT globeeyes_hmm_eigen_POPULATED)
    FetchContent_Populate(globeeyes_hmm_eigen)
  endif()

  add_library(Eigen3::Eigen INTERFACE)
  target_include_directories(Eigen3::Eigen INTERFACE "${globeeyes_hmm_eigen_SOURCE_DIR}")
endfunction()

function(globeeyes_hmm_fetch_nlohmann_json)
  find_package(nlohmann_json 3.11 QUIET)
  if(TARGET nlohmann_json::nlohmann_json)
    return()
  endif()

  message(STATUS "globeeyes_hmm: fetching nlohmann/json")
  FetchContent_Declare(
    globeeyes_hmm_nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
  )
  FetchContent_MakeAvailable(globeeyes_hmm_nlohmann_json)
endfunction()

function(globeeyes_hmm_fetch_catch2)
  find_package(Catch2 3 QUIET)
  if(TARGET Catch2::Catch2WithMain)
    return()
  endif()

  message(STATUS "globeeyes_hmm: fetching Catch2")
  FetchContent_Declare(
    globeeyes_hmm_catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.4
  )
  FetchContent_MakeAvailable(globeeyes_hmm_catch2)
endfunction()

function(globeeyes_hmm_enable_tests)
  globeeyes_hmm_fetch_catch2()

  add_executable(globeeyes_hmm_tests
    tests/test_logsumexp.cpp
    tests/test_forward_backward_small_exact.cpp
    tests/test_viterbi_known_case.cpp
    tests/test_em_monotone_loglik.cpp
    tests/test_forecast_powers.cpp
    tests/test_serde_roundtrip.cpp
    tests/test_student_t_emission.cpp
    tests/test_aic_bic.cpp
    tests/test_topology.cpp
  )
  target_link_libraries(globeeyes_hmm_tests PRIVATE globeeyes_hmm::globeeyes_hmm Catch2::Catch2WithMain)
  add_test(NAME globeeyes_hmm_tests COMMAND globeeyes_hmm_tests)
endfunction()

globeeyes_hmm_fetch_eigen()
globeeyes_hmm_fetch_nlohmann_json()
