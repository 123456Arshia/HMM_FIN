cmake_minimum_required(VERSION 3.20)

project(globeeyes_hmm VERSION 0.1.0 LANGUAGES CXX)

option(GLOBEEYES_HMM_BUILD_TESTS "Build unit tests" ON)
option(GLOBEEYES_HMM_BUILD_APPS "Build CLI apps" ON)
option(GLOBEEYES_HMM_BUILD_STUDIES "Build the reproducible inference and forecasting studies" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/Dependencies.cmake)

add_library(globeeyes_hmm
  src/api.cpp
  src/model.cpp
  src/algorithms/baum_welch.cpp
  src/algorithms/forecast.cpp
  src/algorithms/forward_backward.cpp
  src/algorithms/viterbi.cpp
  src/emissions/discrete.cpp
  src/emissions/factory.cpp
  src/emissions/gaussian.cpp
  src/emissions/student_t.cpp
  src/features/extractor.cpp
  src/io/model_serde.cpp
  src/topology/joint_hmm.cpp
)

add_library(globeeyes_hmm::globeeyes_hmm ALIAS globeeyes_hmm)

target_include_directories(globeeyes_hmm
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_compile_features(globeeyes_hmm PUBLIC cxx_std_17)

target_link_libraries(globeeyes_hmm
  PUBLIC
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
)

if(GLOBEEYES_HMM_BUILD_APPS)
  add_executable(hmm_inspect apps/hmm_inspect.cpp)
  target_link_libraries(hmm_inspect PRIVATE globeeyes_hmm::globeeyes_hmm)

  add_executable(hmm_infer apps/hmm_infer.cpp)
  target_link_libraries(hmm_infer PRIVATE globeeyes_hmm::globeeyes_hmm)

  add_executable(hmm_stream_demo apps/hmm_stream_demo.cpp)
  target_link_libraries(hmm_stream_demo PRIVATE globeeyes_hmm::globeeyes_hmm)

  add_executable(hmm_train apps/hmm_train.cpp)
  target_link_libraries(hmm_train PRIVATE globeeyes_hmm::globeeyes_hmm)
endif()

if(GLOBEEYES_HMM_BUILD_TESTS)
  enable_testing()
  globeeyes_hmm_enable_tests()
  if(GLOBEEYES_HMM_BUILD_APPS)
    add_test(NAME hmm_cli COMMAND ${CMAKE_COMMAND}
      "-Dinfer=$<TARGET_FILE:hmm_infer>"
      "-Dinspect=$<TARGET_FILE:hmm_inspect>"
      "-Dstream=$<TARGET_FILE:hmm_stream_demo>"
      "-Dtrain=$<TARGET_FILE:hmm_train>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cli.cmake")
  endif()
endif()

if(GLOBEEYES_HMM_BUILD_STUDIES)
  add_executable(hmm_state_forecasts studies/state_forecasts.cpp)
  target_link_libraries(hmm_state_forecasts PRIVATE globeeyes_hmm::globeeyes_hmm)
  add_executable(hmm_exhaustive studies/exhaustive.cpp)
  target_link_libraries(hmm_exhaustive PRIVATE globeeyes_hmm::globeeyes_hmm)
  if(GLOBEEYES_HMM_BUILD_TESTS)
    add_test(NAME hmm_exhaustive COMMAND hmm_exhaustive)
  endif()
endif()
