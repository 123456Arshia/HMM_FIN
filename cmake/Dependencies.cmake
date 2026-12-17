include(FetchContent)

if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW) # Rebuild if an archive changes.
endif()

function(globeeyes_hmm_fetch_eigen)
  find_package(Eigen3 3.4 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    return()
  endif()

  message(STATUS "globeeyes_hmm: fetching Eigen3 headers")
  FetchContent_Declare(
    globeeyes_hmm_eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
    URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
    # Use only the headers, skipping Eigen's top-level CMake project.
    SOURCE_SUBDIR Eigen
  )
  FetchContent_MakeAvailable(globeeyes_hmm_eigen)

  add_library(Eigen3::Eigen INTERFACE IMPORTED)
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
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    URL_HASH SHA256=d6c65aca6b1ed68e7a182f4757257b107ae403032760ed6ef121c9d55e81757d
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
    URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.5.4.tar.gz
    URL_HASH SHA256=b7754b711242c167d8f60b890695347f90a1ebc95949a045385114165d606dbb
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
    tests/test_joint_topology.cpp
  )
  target_link_libraries(globeeyes_hmm_tests PRIVATE globeeyes_hmm::globeeyes_hmm Catch2::Catch2WithMain)
  add_test(NAME globeeyes_hmm_tests COMMAND globeeyes_hmm_tests)
endfunction()

globeeyes_hmm_fetch_eigen()
globeeyes_hmm_fetch_nlohmann_json()
