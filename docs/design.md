# Design

`globeeyes_hmm` is a small C++17 library for Hidden Markov Models (HMMs) focused on:

- online filtering (`P(s_t | x_{1:t})`) for streaming feature pipelines
- offline smoothing (`P(s_t | x_{1:T})`) for research/backtests
- Viterbi decoding (`argmax_s P(s_{1:T} | x_{1:T})`)
- regime forecasting (`gamma_t^T A^h`)
- model monitoring via log-likelihood

The core API is intentionally narrow: `Model`, `OnlineHMM`, `BatchHMM`.

## Numerical stability

All inference runs in log-domain with `logsumexp`-based normalization.

## Emissions

Emissions implement a small runtime-polymorphic interface (`Emission`) so downstream modules can depend on stable headers and JSON serialization.

Built-in emissions:

- `GaussianDiagEmission` (`type = "gaussian_diag"`)
- `StudentTDiagEmission` (`type = "student_t_diag"`, `nu` held fixed during EM updates)
- `DiscreteEmission` (`type = "discrete"`, useful for tests and categorical observations)

## Training

Baum–Welch (EM) is implemented for maximum-likelihood estimation:

- E-step: forward-backward to compute `gamma_t(i)` and transition expectations
- M-step: update `pi`, `A`, and emission parameters via `Emission::m_step`

## Factorial and hierarchical models

Use `FactorialHMM` for several hidden chains that evolve independently. Use
`HierarchicalHMM` for nested regimes where a change of coarse regime restarts
the finer levels. Both expose `smooth` and `viterbi` in C++. Training and JSON
serialization currently operate on the individual `Model` objects.

### State transitions

Both models start with the product of the component initial distributions.
At each step, the factorial model applies every chain's own transition matrix.
The hierarchy takes levels in root-to-leaf order. The root always uses its
transition matrix. Each other level uses its own transition matrix when all
its ancestors stay in place. If any ancestor changes, that level draws from
its initial distribution, even if its immediate parent kept the same state.

For example, consider a two-level transition from `(i, u)` to `(j, v)`.
In the factorial model its probability is `A0(i,j) * A1(u,v)`. In the hierarchy
the same expression applies when `i == j`. When `i != j`, the probability
is `A0(i,j) * pi1(v)`. This is a fixed-depth hierarchy with synchronous time
steps and no separate termination states.

### Observations and results

By default, concatenate one observation vector per component, in constructor
order. A component scores only its own block. The joint likelihood of an
observation given the state tuple is the product of those emission densities.

The following example uses two copies of the sample model, each with a
one-dimensional observation. Run it from the repository root.

```cpp
#include "globeeyes/hmm/io/model_serde.hpp"
#include "globeeyes/hmm/topology/FHMM.hpp"
#include "globeeyes/hmm/topology/HHMM.HPP"

#include <iostream>

int main() {
  using namespace globeeyes::hmm;
  const auto model = load_model_json("examples/regimes.json");
  FactorialHMM chains({model, model});
  HierarchicalHMM levels({model, model});
  Observations obs{Eigen::Vector2d(-1.0, 0.9), Eigen::Vector2d(1.0, -0.8)};
  const auto posterior = chains.smooth(obs);
  const auto path = levels.viterbi(obs);
  for (int id : path.states) {
    const auto states = levels.decode_state(id);
    std::cout << states[0] << " " << states[1] << "\n";
  }
  std::cout << posterior.gamma << "\n";
}
```

For `T` observations and `S` joint states, `log_alpha`, `log_beta` and `gamma` have
shape `T × S`. Each column and Viterbi state ID represents a tuple. The last
component varies fastest. With two and three states, IDs 0 through 5 mean
`(0,0)`, `(0,1)`, `(0,2)`, `(1,0)`, `(1,1)` and `(1,2)`. Sum the corresponding
columns of `gamma` to get a component's marginal probability.

### A shared observation

Pass a joint emission as the second constructor argument when several hidden
states jointly explain one measurement. It replaces the component emissions
and must have one row per joint state in the order above. For two binary
chains, a categorical sensor that reports whether their states agree can be
specified as follows with `globeeyes/hmm/emissions/discrete.hpp` included.

```cpp
Matrix sensor(4, 2);
sensor << 0, 1,   // (0,0) emits 1
          1, 0,   // (0,1) emits 0
          1, 0,   // (1,0) emits 0
          0, 1;   // (1,1) emits 1
FactorialHMM coupled({model, model}, std::make_unique<DiscreteEmission>(sensor));
auto result = coupled.smooth({Vector::Ones(1), Vector::Zero(1)});
```

### Cost

For component state counts `K_i`, the number of joint states is `S = product(K_i)`.
The inference algorithms apply transitions one component at a time in log space.
Transition work takes `O(T × S × sum(K_i))` time. Batch storage takes `O(T × S)`
space, plus the models. The algorithms never construct an `S × S` transition
matrix, though the number of joint states still grows exponentially with the
number of components.
