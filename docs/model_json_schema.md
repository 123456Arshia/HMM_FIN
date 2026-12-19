# Model JSON format

A `globeeyes.hmm.model.v1` file describes one fitted or initial
[`Model`](../src/model.cpp). It stores probabilities and emission parameters.
Keep observations, preprocessing, state labels and the current filter state
separately. For a [joint model](design.md#factorial-and-hierarchical-models),
save each component and recreate the topology in C++.

## A complete categorical model

`load_model_json(path)` reads the following file. `save_model_json(model, path)`
writes the same format. Both are declared in
[`model_serde.hpp`](../include/globeeyes/hmm/io/model_serde.hpp).

```json
{
  "schema": "globeeyes.hmm.model.v1",
  "K": 2,
  "d": 1,
  "pi": [0.6, 0.4],
  "A": [[0.91, 0.09], [0.12, 0.88]],
  "emission": {
    "type": "discrete",
    "K": 2,
    "categories": 2,
    "probabilities": [[0.77, 0.23], [0.27, 0.73]]
  }
}
```

Here the probability of moving from state 0 to state 1 is 0.09.
Conditional on state 1, the probability of observing category 0 is 0.27.

## Top-level fields

| Field | Shape or value | Meaning |
| --- | --- | --- |
| `schema` | `"globeeyes.hmm.model.v1"` | Written on save. If present on load, it must match exactly. |
| `K` | Positive integer | Number of hidden states. |
| `d` | Positive integer | Observation dimension. Inferred from the emission if omitted. |
| `pi` | Length `K` | Distribution of the first hidden state, before observing the first value. |
| `A` | `K × K` | Transition probabilities, with source states in rows and destinations in columns. |
| `emission` | Object | One of the [registered families](../src/emissions/factory.cpp) below. |

Use finite numbers and rectangular arrays of rows. `pi` and each row of `A`
must be non-negative and sum to one. Validation checks that the absolute log
of each sum is at most $10^{-6}$. Zeros are allowed and become $-\infty$ in
log space. A positive [training pseudocount](math.md#baumwelch-training)
can give a zero entry positive mass.

## Emission objects

All families require `type` and `K`. The state count and row order must agree
with the outer model. Continuous families also require `d` inside `emission`,
even when the outer `d` is omitted.

### Gaussian diagonal

[`gaussian_diag`](../src/emissions/gaussian.cpp) uses a `K × d` matrix of
`means` and a `K × d` matrix of strictly positive `variances`. Each row
specifies a Gaussian with diagonal covariance. In
[`examples/regimes.json`](../examples/regimes.json), variance 0.25 gives a
standard deviation of 0.5 in each state.

### Student-t diagonal

[`student_t_diag`](../src/emissions/student_t.cpp) uses the same two matrix
shapes. This object can replace `emission` in the example above.

```json
{
  "type": "student_t_diag",
  "K": 2,
  "d": 1,
  "means": [[-1.0], [1.0]],
  "variances": [[0.25], [0.25]],
  "nu": [4.0, 8.0],
  "min_variance": 1e-8
}
```

`means` contains locations. `variances` contains the positive diagonal of the
**scale matrix** of a multivariate Student-t distribution. All coordinates
share one radial term per state. For $\nu_i>2$, a scale entry $v$ after
flooring gives marginal variance $v\nu_i/(\nu_i-2)$. For example, the first
state above has variance 0.5. There is no finite variance for $\nu_i\leq2$.

`nu` supplies one finite, positive degree-of-freedom parameter per state.
The reader also accepts `dof` when `nu` is absent. Training holds these
parameters fixed. Both continuous families accept an optional positive,
finite `min_variance`, defaulting to `1e-8`. It floors the diagonal entries
during scoring and parameter updates.

### Discrete categorical

[`discrete`](../src/emissions/discrete.cpp) requires `categories`, a positive
integer $M$, and a `K × M` matrix of `probabilities`. The constructor normalises
each non-negative row with positive finite total mass. The observation
dimension is always one. Supply a vector containing one integer category ID
between 0 and $M-1$, even when there are many categories.
