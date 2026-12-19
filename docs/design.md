# Library design

A [`Model`](../src/model.cpp) owns an initial distribution, a transition matrix
and one emission object. `Model::from_probabilities` accepts probabilities.
The direct constructor accepts their natural logarithms. Copying the model
clones the emission, so fitting a copy leaves the original parameters intact.

## Choosing an inference method

The [C++ API](../include/globeeyes/hmm/api.hpp) accepts observations in time
order. Each observation is a length-`d` vector. State indices start at zero.
For a sequence of length `T` and `K` states, the methods answer different questions.

| Question | Method | Output |
| --- | --- | --- |
| What do we know after receiving this observation? | `OnlineHMM::step` | Length-`K` filtered `gamma`, incremental and cumulative log-likelihoods |
| What did we know at each point in this sequence? | `BatchHMM::filter` | `T × K` filtered probabilities and sequence log-likelihood |
| How does the whole sequence change our estimate of each past state? | `BatchHMM::smooth` | `T × K` smoothed probabilities, forward and backward log scores, sequence log-likelihood |
| Which complete state path best explains the sequence? | `BatchHMM::viterbi` | `T` state IDs and the joint log score of the path and observations |

[The online filter](../src/api.cpp) stores only the current state weights
and a running score. After `reset()`, `gamma()` contains zeros until the first
successful `step` uses the model's initial distribution. Reset between
independent sequences. Batch methods start a fresh sequence on every call.

For a forecast after an online update, pass the returned `StepResult::gamma`,
`model.a()` and a non-negative horizon to
[`forecast_distribution`](../include/globeeyes/hmm/algorithms/forecast.hpp).
The [equations](math.md) explain how to interpret each probability and score.

## Implementation boundaries

- [`Emission`](../include/globeeyes/hmm/emissions/emission_concept.hpp) supplies
  the per-state log score, dimensions, cloning, parameter updates and JSON output.
  A custom emission also needs an entry in the [factory](../src/emissions/factory.cpp)
  to load from [JSON](model_json_schema.md).
- [Batch inference](../src/algorithms/batch_inference.hpp) separates emissions
  from transitions. Smoothing sums over predecessors in log space. Viterbi
  maximises over them and keeps predecessor IDs for backtracking.
- For an ordinary dense model, transition work takes $O(TK^2)$ time. Excluding
  the model and input, the online filter uses $O(K)$ space and batch inference
  uses $O(TK)$. Emission scoring adds a cost that depends on the observation
  dimension and family.

## Other single-chain variants

| Header | Scope |
| --- | --- |
| [`LHMM.HPP`](../include/globeeyes/hmm/topology/LHMM.HPP) | Constructs and checks left-to-right transition matrices. Ordinary Baum–Welch updates can reopen forbidden transitions. |
| [`ARHMM.HPP`](../include/globeeyes/hmm/topology/ARHMM.HPP) | Concatenates current and previous observations. Supply the first lag and a model with twice the original dimension. The wrapper scores the augmented vector. |
| [`NSHMM.HPP`](../include/globeeyes/hmm/topology/NSHMM.HPP) | Supports filtering and smoothing with one transition matrix per adjacent pair. Online `step_next` takes the preceding transition in log space. |
| [`hidden_semimarkov_model.hpp`](../include/globeeyes/hmm/topology/hidden_semimarkov_model.hpp) | Stores and validates explicit duration distributions. Column zero is a duration of one step. Duration-aware inference is outside this class. |

## Factorial and hierarchical models

Use [`FactorialHMM`](../include/globeeyes/hmm/topology/FHMM.hpp) for several hidden chains that evolve independently. Use
[`HierarchicalHMM`](../include/globeeyes/hmm/topology/HHMM.HPP) for nested regimes where a change of coarse regime restarts
the finer levels. Both expose `smooth` and `viterbi` in C++. Training and JSON
serialisation currently operate on the individual `Model` objects.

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
columns of `gamma` to get a component's marginal probability. The Viterbi
output maximises the joint path score over all components and all time steps.

### A shared observation

Pass a joint emission as the second constructor argument when several hidden
states jointly explain one measurement. It replaces the component emissions
and must have one row per joint state in the order above. For two binary
chains, a categorical sensor that reports whether their states agree can be
specified by adding the following block inside the previous example's `main`
function. Include `globeeyes/hmm/emissions/discrete.hpp` and `<memory>` at the
top of the file.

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
The [inference algorithms](../src/topology/joint_hmm.cpp) apply transitions one component at a time in log space.
Transition work takes `O(T × S × sum(K_i))` time. Batch storage takes `O(T × S)`
space, plus the models. The algorithms never construct an `S × S` transition
matrix, though the number of joint states still grows exponentially with the
number of components.

The [joint-model tests](../tests/test_joint_topology.cpp) compare smoothing
and decoding with explicit path enumeration, exercise a shared sensor and
check a three-level reset.
