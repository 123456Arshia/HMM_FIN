# Model JSON schema (`globeeyes.hmm.model.v1`)

Top-level object fields:

- `schema`: `"globeeyes.hmm.model.v1"`
- `K`: number of hidden states
- `d`: observation dimension (redundant but validated)
- `pi`: length-`K` initial distribution (probability space)
- `A`: `K x K` transition matrix (probability space, rows sum to 1)
- `emission`: emission-specific object (see below)

## Emission objects

### Gaussian diagonal (`type = "gaussian_diag"`)

- `type`: `"gaussian_diag"`
- `K`: number of states
- `d`: observation dimension
- `means`: `K x d`
- `variances`: `K x d` (strictly positive)
- `min_variance` (optional): floor applied in likelihood and EM updates

### Student-t diagonal (`type = "student_t_diag"`)

- `type`: `"student_t_diag"`
- `K`: number of states
- `d`: observation dimension
- `means`: `K x d`
- `variances`: `K x d` (strictly positive)
- `nu`: length-`K` vector of degrees of freedom (finite and `> 0`)
- `min_variance` (optional): floor applied in likelihood and EM updates
- Note: current EM training updates `means`/`variances` but holds `nu` fixed.

### Discrete categorical (`type = "discrete"`)

Observations are encoded as 1D vectors where `x(0)` is the integer category id.

- `type`: `"discrete"`
- `K`: number of states
- `categories`: number of categories `M`
- `probabilities`: `K x M` (rows normalized)
