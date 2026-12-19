// Compare log-domain library calls with direct, finite sums of joint probabilities.
#include "globeeyes/hmm/algorithms/forecast.hpp"
#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/emissions/discrete.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace globeeyes::hmm;
using Pair = std::array<long double, 2>;
constexpr Pair initial{0.60L, 0.40L};
constexpr Pair transition[2]{{0.91L, 0.09L}, {0.12L, 0.88L}};
constexpr Pair emission[2]{{0.77L, 0.23L}, {0.27L, 0.73L}};
constexpr int max_length = 8;
constexpr int max_horizon = 8;
constexpr long double tolerance = 1e-11L;

Model make_model() {
  Vector pi(2);
  Matrix a(2, 2), b(2, 2);
  for (int i = 0; i < 2; ++i) {
    pi(i) = static_cast<double>(initial[i]);
    for (int j = 0; j < 2; ++j) {
      a(i, j) = static_cast<double>(transition[i][j]);
      b(i, j) = static_cast<double>(emission[i][j]);
    }
  }
  return Model::from_probabilities(pi, a, std::make_unique<DiscreteEmission>(b));
}

// Bit t is the observation or hidden state at time t, starting at zero.
int bit(int word, int t) { return (word >> t) & 1; }

long double joint(int word, int path, int length) {
  long double mass = initial[bit(path, 0)];
  for (int t = 0; t < length; ++t) {
    const int state = bit(path, t);
    if (t > 0) mass *= transition[bit(path, t - 1)][state];
    mass *= emission[state][bit(word, t)];
  }
  return mass;
}

struct Reference {
  long double evidence = 0;
  long double best = 0;
  std::array<Pair, max_length> posterior{};
};

Reference enumerate(int word, int length) {
  Reference result;
  for (int path = 0; path < (1 << length); ++path) {
    const auto mass = joint(word, path, length);
    result.evidence += mass;
    result.best = std::max(result.best, mass);
    for (int t = 0; t < length; ++t) result.posterior[t][bit(path, t)] += mass;
  }
  for (int t = 0; t < length; ++t) {
    for (auto& p : result.posterior[t]) p /= result.evidence;
  }
  return result;
}

struct Metric {
  const char* name;
  long double maximum = 0;
  int count = 0;

  void check(long double actual, long double expected) {
    const long double error = std::abs(actual - expected);
    if (!std::isfinite(error)) throw std::runtime_error(std::string(name) + " is non-finite");
    maximum = std::max(error, maximum);
    ++count;
  }
};

int run() {
  const Model model = make_model();
  const Matrix a = model.a();
  const BatchHMM batch(model);
  OnlineHMM online(model);
  Metric evidence{"Batch log likelihood"}, cumulative{"Online log likelihood"},
      increment{"Online log increment"}, filtering{"Batch filtering"},
      streaming{"Online filtering"}, smoothing{"Smoothing"},
      viterbi{"Viterbi log joint"}, path_score{"Decoded path log joint"},
      forecast{"State forecast"};
  std::array<std::vector<Reference>, max_length + 1> cache;
  int sequences = 0, paths = 0, positions = 0;

  for (int length = 1; length <= max_length; ++length) {
    long double total = 0;
    for (int word = 0; word < (1 << length); ++word) {
      cache[length].push_back(enumerate(word, length));
      const Reference& full = cache[length].back();
      total += full.evidence;
      ++sequences;
      paths += 1 << length;
      positions += length;

      Observations observations;
      for (int t = 0; t < length; ++t) observations.push_back(Vector::Constant(1, bit(word, t)));
      const auto filtered = batch.filter(observations);
      const auto smoothed = batch.smooth(observations);
      if (filtered.gamma.rows() != length || smoothed.gamma.rows() != length ||
          filtered.gamma.cols() != 2 || smoothed.gamma.cols() != 2) {
        throw std::runtime_error("Unexpected batch posterior dimensions");
      }
      evidence.check(filtered.log_likelihood, std::log(full.evidence));
      evidence.check(smoothed.log_likelihood, std::log(full.evidence));

      online.reset();
      long double previous = 1;
      for (int t = 0; t < length; ++t) {
        // Only the prefix through t is available to the two filters.
        const Reference& prefix = cache[t + 1][word & ((1 << (t + 1)) - 1)];
        const auto step = online.step(observations[t]);
        if (step.gamma.size() != 2) throw std::runtime_error("Unexpected online dimensions");
        cumulative.check(step.log_likelihood_cumulative, std::log(prefix.evidence));
        increment.check(step.log_likelihood_increment, std::log(prefix.evidence / previous));
        previous = prefix.evidence;
        for (int i = 0; i < 2; ++i) {
          filtering.check(filtered.gamma(t, i), prefix.posterior[t][i]);
          streaming.check(step.gamma(i), prefix.posterior[t][i]);
          smoothing.check(smoothed.gamma(t, i), full.posterior[t][i]);
        }
      }

      const auto decoded = batch.viterbi(observations);
      if (decoded.states.size() != observations.size()) throw std::runtime_error("Wrong path length");
      int path = 0;
      for (int t = 0; t < length; ++t) {
        const int state = decoded.states[t];
        if (state != 0 && state != 1) throw std::runtime_error("Invalid decoded state");
        path |= state << t;
      }
      // Score the path itself as well as the reported optimum. Tied optima are valid.
      viterbi.check(decoded.log_probability, std::log(full.best));
      path_score.check(std::log(joint(word, path, length)), std::log(full.best));

      Pair p = full.posterior[length - 1];
      for (int h = 0; h <= max_horizon; ++h) {
        const auto predicted = forecast_distribution(online.gamma(), a, h);
        if (predicted.size() != 2) throw std::runtime_error("Wrong forecast size");
        for (int i = 0; i < 2; ++i) forecast.check(predicted(i), p[i]);
        p = {p[0] * transition[0][0] + p[1] * transition[1][0],
             p[0] * transition[0][1] + p[1] * transition[1][1]};
      }
    }
    if (!std::isfinite(total) || std::abs(total - 1) > tolerance) {
      throw std::runtime_error("Reference probabilities do not sum to one");
    }
  }

  std::cout << "Binary strings of lengths 1.." << max_length << " | " << sequences
            << " sequences | " << paths << " observation/path pairs | " << positions
            << " positions\nForecast horizons 0.." << max_horizon << " | "
            << forecast.count / 2 << " distributions | long double precision "
            << std::numeric_limits<long double>::digits << " bits\n"
            << "Metric                    Scalars    Max absolute error\n";
  bool ok = true;
  for (const Metric& m : {evidence, cumulative, increment, filtering, streaming,
                          smoothing, viterbi, path_score, forecast}) {
    std::cout << std::left << std::setw(26) << m.name << std::right << std::setw(7)
              << m.count << "    " << std::scientific << std::setprecision(3)
              << m.maximum << '\n';
    if (m.count == 0 || m.maximum > tolerance) ok = false;
  }
  std::cout << (ok ? "PASS" : "FAIL") << " | absolute tolerance " << tolerance << '\n';
  return ok ? 0 : 1;
}

}  // namespace

int main() {
  try {
    return run();
  } catch (const std::exception& error) {
    std::cerr << "FAIL | " << error.what() << '\n';
    return 1;
  }
}
