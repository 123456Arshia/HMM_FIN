#pragma once

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/types.hpp"

#include <cmath>
#include <limits>
#include <string>

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {

// Validate the JSON value before narrowing. A negative size would suppress
// shape checks, and get<int>() alone silently truncates fractional values.
inline int dimension_from_json(const nlohmann::json& object, const char* key) {
  const auto& value = object.at(key);
  if (!value.is_number_integer() || value < 1 || value > std::numeric_limits<int>::max()) {
    throw HMMError(std::string(key) + " must be a positive integer in range");
  }
  return value.get<int>();
}

inline Real finite_real_from_json(const nlohmann::json& value) {
  if (!value.is_number() || !std::isfinite(value.get<Real>())) {
    throw HMMError("Expected a finite numeric model parameter");
  }
  return value.get<Real>();
}

inline Vector vector_from_json(const nlohmann::json& j, int expected_size) {
  if (!j.is_array()) {
    throw HMMError("vector_from_json: expected JSON array");
  }
  if (expected_size >= 0 && j.size() != static_cast<std::size_t>(expected_size)) {
    throw HMMError("vector_from_json: unexpected array size");
  }

  Vector v(static_cast<Index>(j.size()));
  for (Index i = 0; i < v.size(); ++i) {
    v(i) = finite_real_from_json(j.at(static_cast<std::size_t>(i)));
  }
  return v;
}

inline Matrix matrix_from_json(const nlohmann::json& j, int expected_rows, int expected_cols) {
  if (!j.is_array()) {
    throw HMMError("matrix_from_json: expected JSON array of arrays");
  }
  if (expected_rows >= 0 && j.size() != static_cast<std::size_t>(expected_rows)) {
    throw HMMError("matrix_from_json: unexpected row count");
  }

  if (j.empty()) {
    return Matrix{};
  }

  const auto cols = j.at(0).size();
  if (expected_cols >= 0 && cols != static_cast<std::size_t>(expected_cols)) {
    throw HMMError("matrix_from_json: unexpected column count");
  }

  for (const auto& row : j) {
    if (!row.is_array() || row.size() != cols) {
      throw HMMError("matrix_from_json: ragged row");
    }
  }
  Matrix m(static_cast<Index>(j.size()), static_cast<Index>(cols));
  for (Index r = 0; r < m.rows(); ++r) {
    const auto& row = j.at(static_cast<std::size_t>(r));
    for (Index c = 0; c < m.cols(); ++c) {
      m(r, c) = finite_real_from_json(row.at(static_cast<std::size_t>(c)));
    }
  }
  return m;
}

inline nlohmann::json vector_to_json(const Eigen::Ref<const Vector>& v) {
  nlohmann::json j = nlohmann::json::array();
  for (Index i = 0; i < v.size(); ++i) {
    j.push_back(v(i));
  }
  return j;
}

inline nlohmann::json matrix_to_json(const Eigen::Ref<const Matrix>& m) {
  nlohmann::json j = nlohmann::json::array();
  for (Index r = 0; r < m.rows(); ++r) {
    nlohmann::json row = nlohmann::json::array();
    for (Index c = 0; c < m.cols(); ++c) {
      row.push_back(m(r, c));
    }
    j.push_back(std::move(row));
  }
  return j;
}

}  // namespace globeeyes::hmm

