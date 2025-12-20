#pragma once

#include "globeeyes/hmm/error.hpp"
#include "globeeyes/hmm/types.hpp"

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {

inline Vector vector_from_json(const nlohmann::json& j, int expected_size) {
  if (!j.is_array()) {
    throw HMMError("vector_from_json: expected JSON array");
  }
  if (expected_size >= 0 && static_cast<int>(j.size()) != expected_size) {
    throw HMMError("vector_from_json: unexpected array size");
  }

  Vector v(static_cast<Index>(j.size()));
  for (Index i = 0; i < v.size(); ++i) {
    v(i) = j.at(static_cast<std::size_t>(i)).get<Real>();
  }
  return v;
}

inline Matrix matrix_from_json(const nlohmann::json& j, int expected_rows, int expected_cols) {
  if (!j.is_array()) {
    throw HMMError("matrix_from_json: expected JSON array of arrays");
  }
  if (expected_rows >= 0 && static_cast<int>(j.size()) != expected_rows) {
    throw HMMError("matrix_from_json: unexpected row count");
  }

  const int rows = static_cast<int>(j.size());
  if (rows == 0) {
    return Matrix{};
  }

  const int cols = static_cast<int>(j.at(0).size());
  if (expected_cols >= 0 && cols != expected_cols) {
    throw HMMError("matrix_from_json: unexpected column count");
  }

  Matrix m(rows, cols);
  for (int r = 0; r < rows; ++r) {
    const auto& row = j.at(static_cast<std::size_t>(r));
    if (!row.is_array() || static_cast<int>(row.size()) != cols) {
      throw HMMError("matrix_from_json: ragged row");
    }
    for (int c = 0; c < cols; ++c) {
      m(r, c) = row.at(static_cast<std::size_t>(c)).get<Real>();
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

