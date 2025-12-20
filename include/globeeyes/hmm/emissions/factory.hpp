#pragma once

#include "globeeyes/hmm/emissions/emission_concept.hpp"

#include <memory>

#include <nlohmann/json.hpp>

namespace globeeyes::hmm {

std::unique_ptr<Emission> emission_from_json(const nlohmann::json& j);

}  // namespace globeeyes::hmm

