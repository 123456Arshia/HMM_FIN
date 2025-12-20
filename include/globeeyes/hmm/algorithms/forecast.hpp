#pragma once

#include "globeeyes/hmm/types.hpp"

namespace globeeyes::hmm {

Matrix transition_power(const Eigen::Ref<const Matrix>& transition, int horizon);

Vector forecast_distribution(const Eigen::Ref<const Vector>& gamma_t,
                             const Eigen::Ref<const Matrix>& transition,
                             int horizon);

}  // namespace globeeyes::hmm

