# GlobeEyes HMM

A C++17 library for estimating hidden states from noisy sequences. Follow a stream as it arrives, revisit past estimates with later evidence, decode a complete state path or forecast the next state.

[**Technical report**](report/report.pdf) · [**Reproduce the study**](studies/README.md) · [C++ guide](docs/design.md) · [Mathematics](docs/math.md) · [Model files](docs/model_json_schema.md) · [Build status](https://github.com/123456Arshia/HMM_FIN/actions/workflows/ci.yml)

## What did we know at step 10?

A zero interrupts a run of ones. Does it signal a change in the hidden state? The answer depends on when we ask.

![At step 10, the filtered probability of state 1 is 34.1 percent and the smoothed probability is 74.1 percent. The Viterbi path stays in state 1 from steps 8 through 14.](docs/figures/inference.svg)

| Question | Method | Answer at step 10 |
|---|---|---|
| How likely is state 1 given the first ten symbols? | Filtering | **34.1%** |
| How likely was state 1 once all 24 symbols were available? | Smoothing | **74.1%** |
| Which state appears in the most probable complete path? | Viterbi decoding | **State 1** |
| What was the chance of state 1 at step 11, before seeing its symbol? | One-step forecasting | **35.9%** |

[Download the interactive example](https://raw.githubusercontent.com/123456Arshia/HMM_FIN/main/docs/explorer.html) and open the saved HTML file in your browser. Move from 10 to 24 observations. The filter at step 10 stays fixed while the smoother revises the past. The [underlying estimates](results/trace.csv) are available for every prefix.

## Run it locally

Use a C++17 compiler and CMake 3.20 or later. CMake looks for Eigen 3.4, nlohmann/json 3.11 and Catch2 3, then downloads [pinned archives](cmake/Dependencies.cmake) for missing dependencies. Only the tests use Catch2.

```sh
git clone https://github.com/123456Arshia/HMM_FIN.git
cd HMM_FIN
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure --no-tests=error
```

Run the three views of the [binary example](examples/persistent.json) above.

```sh
./build/hmm_infer examples/persistent.json examples/symbols.csv online
./build/hmm_infer examples/persistent.json examples/symbols.csv smooth
./build/hmm_infer examples/persistent.json examples/symbols.csv viterbi
```

`online` writes one JSON record per step. Its tenth record contains `gamma[1] ≈ 0.340666` and `forecast[0][1] ≈ 0.359126`. Forecast rows correspond to horizons 1, 5 and 20. `smooth` prints the sequence log likelihood and a matrix of posterior probabilities. `viterbi` prints the joint log probability of the best path and the observations, then the path.

<details>
<summary><strong>Fit and inspect a Gaussian model with all four command-line tools</strong></summary>

The [second example](examples/observations.csv) contains 12 synthetic scalar observations. First decode them using the supplied parameters.

```sh
./build/hmm_infer examples/regimes.json examples/observations.csv viterbi
```

```text
log_probability=-10.1637
0,0,0,0,1,1,1,1,0,0,0,0
```

Then fit a model, inspect it and run the streaming filter.

```sh
./build/hmm_train examples/regimes.json examples/observations.csv build/trained.json 10
./build/hmm_inspect build/trained.json
./build/hmm_stream_demo build/trained.json < examples/observations.csv
```

The iteration log reports the likelihood before each update. The final line scores the saved parameters on the same data. This example demonstrates the training interface only.

CSV input has no header. Each row holds `d` finite comma-separated values, or one zero-based category ID for a discrete model. The stream demo takes whitespace-separated values. Training requires a sequence of at least two observations.

</details>

## How reliable are the forecasts?

**Implementation check.** For one two-state model, [direct enumeration](studies/exhaustive.md) considers every binary sequence of lengths 1 through 8 and all 87,380 observation–path pairs. The largest absolute discrepancy across the reference run was below `5 × 10⁻¹⁵`. The automated check allows `10⁻¹¹` for floating-point variation.

**Model check.** What if the data change state faster than the model expects? A [controlled simulation](studies/README.md) compares one-step forecasts against a constant probability of 3/7. Each row uses 256 simulated sequences. Lower Brier scores are better.

| True switching | Assumed switching | Model | Constant | Gain ± Monte Carlo SE |
|---|---|---:|---:|---:|
| Persistent | Persistent | 0.18201 | 0.24453 | +0.06252 ± 0.00136 |
| Fast | Persistent | 0.28665 | 0.24513 | −0.04152 ± 0.00090 |
| Fast | Fast | 0.24472 | 0.24513 | +0.00041 ± 0.00009 |

The last two rows use identical sequences. Assuming persistence made forecasts worse than the constant baseline. With the correct fast transition matrix, the model recovered only a small advantage. These scores measure hidden-state forecasts in simulation. No market data, returns or trading strategies were evaluated.

[All horizons and standard errors](results/summary.csv) · [Raw sequences](results/sequences.csv) · [Independent scoring code](studies/analyse.py)

## Use the library in C++

Link `globeeyes_hmm::globeeyes_hmm` after adding this project with `add_subdirectory`. The [online API](include/globeeyes/hmm/api.hpp) takes one vector per step. For the first observation of the worked example, run the following from the repository root.

```cpp
#include "globeeyes/hmm/algorithms/forecast.hpp"
#include "globeeyes/hmm/api.hpp"
#include "globeeyes/hmm/io/model_serde.hpp"
#include <iostream>

int main() {
  using namespace globeeyes::hmm;
  const auto model = load_model_json("examples/persistent.json");
  OnlineHMM filter(model);
  const auto step = filter.step(Vector::Constant(1, 0.0));
  const auto next = forecast_distribution(step.gamma, model.a(), 1);
  std::cout << step.gamma(1) << " -> " << next(1) << '\n';
}
```

| Capability | Scope |
|---|---|
| [Single chain](docs/math.md) | Online and batch filtering, smoothing, Viterbi, state forecasts and Baum–Welch fitting on one sequence |
| [Emission models](docs/model_json_schema.md) | Categorical, diagonal Gaussian and diagonal Student-t with fixed degrees of freedom |
| [Factorial and hierarchical models](docs/design.md#factorial-and-hierarchical-models) | Exact batch smoothing and decoding over joint states. Cost grows with the product of the component state counts. |
| [Other variants](docs/design.md#other-single-chain-variants) | Time-varying transitions, left-to-right and lag helpers, and validation of duration tables |

For a library-only build, disable `GLOBEEYES_HMM_BUILD_APPS`, `GLOBEEYES_HMM_BUILD_TESTS` and `GLOBEEYES_HMM_BUILD_STUDIES` with `-D<name>=OFF`.

## Reproducibility

The [validation guide](studies/README.md) explains how to regenerate the data and audit each score with Python's standard library. The [technical report](report/report.pdf) documents the assumptions, results and limitations. See [citation metadata](CITATION.cff) for the software and include the commit you used when reporting results.
