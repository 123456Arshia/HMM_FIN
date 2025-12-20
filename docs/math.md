# Math notes

## Forward recursion (log-domain)

Let `log_alpha[t, i] = log P(x_{1:t}, s_t=i)`.

- `log_alpha[0, i] = log_pi[i] + log_b_i(x_0)`
- `log_alpha[t, j] = log_b_j(x_t) + logsumexp_i(log_alpha[t-1, i] + log_A[i, j])`

Sequence log-likelihood:

- `logL = logsumexp_i(log_alpha[T-1, i])`

## Backward recursion

Let `log_beta[t, i] = log P(x_{t+1:T} | s_t=i)`.

- `log_beta[T-1, i] = 0`
- `log_beta[t, i] = logsumexp_j(log_A[i, j] + log_b_j(x_{t+1}) + log_beta[t+1, j])`

## Smoothed posterior

- `gamma[t, i] = exp(log_alpha[t, i] + log_beta[t, i] - logL)`

