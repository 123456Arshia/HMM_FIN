#pragma once

#include <Eigen/Dense>

#include <cstddef>
#include <vector>

namespace globeeyes::hmm {

using Real = double;
using Index = Eigen::Index;

using Vector = Eigen::VectorXd;
using RowVector = Eigen::RowVectorXd;
using Matrix = Eigen::MatrixXd;

using Observation = Vector;
using Observations = std::vector<Observation>;

}  // namespace globeeyes::hmm

