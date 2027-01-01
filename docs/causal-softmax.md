# Why masking and renormalizing works

For one row of attention scores, masking future tokens after softmax and
renormalizing gives the same weights as applying softmax only to the
current and past tokens.

## Proof

Let $s_1,\ldots,s_n$ be the scaled scores for a query at position $k$.
The query can attend to positions $1$ through $k$.

First, apply softmax over all $n$ positions. Every weight shares the same
denominator $Z$, which includes the future scores.

$$
Z = \sum_{j=1}^{n} e^{s_j},
\qquad
w_i = \frac{e^{s_i}}{Z}.
$$

The causal mask sets future weights to zero.

$$
\tilde{w}_i =
\begin{cases}
e^{s_i}/Z & i \le k, \\
0 & i > k.
\end{cases}
$$

Now divide each remaining weight by the sum of the masked row.
For $i \le k$, the common factor $1/Z$ cancels.

$$
\begin{aligned}
w'_i
&= \frac{\tilde{w}_i}{\sum_{j=1}^{n}\tilde{w}_j} \\
&= \frac{e^{s_i}/Z}{\sum_{j=1}^{k}(e^{s_j}/Z)} \\
&= \frac{(1/Z)e^{s_i}}{(1/Z)\sum_{j=1}^{k}e^{s_j}} \\
&= \frac{e^{s_i}}{\sum_{j=1}^{k}e^{s_j}}.
\end{aligned}
$$

This is exactly softmax over positions $1$ through $k$. Future weights
remain zero, and no future score appears in the remaining weights.

## Numerical precision

The proof assumes exact arithmetic. In floating-point arithmetic, a very
large future score can cause all allowed weights to round to zero. Dividing
by their sum then produces NaNs. Setting future scores to $-\infty$ before
softmax avoids this failure when the allowed scores are finite.
