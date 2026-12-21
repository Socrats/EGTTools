# Birth-death and death-birth processes

This page specifies the birth-death (BD) and death-birth (DB) Moran processes in a structured
population, and the closed-form results used to check them. The population, its structure (the
interaction and replacement graphs), fitness, mutation and the exact chain are on
[the structured populations page](networks.md) (cited as N 2.1, N 4.5, ...); fixation
probabilities are defined on [the fixation page](fixation.md) (F 2.1, F 2.2).
`tests/test_network_reference.py` checks the transcription in `tests/network_reference.py` against
every result below.

## 1. Weights

**Definition 1.1 (Reproductive weight).** An individual with fitness $f_i$ (N 3.2) has weight
$w_i = e^{\beta f_i}$, with $\beta \ge 0$ the intensity of selection ($\beta = 0$ is neutral). The
weights are computed relative to the largest fitness; only their ratios matter.

## 2. Update rules

Neighbourhoods $\mathcal N(i)$ and degrees $d_i$ are those of the replacement graph (N 2.1).

**Definition 2.1 (Birth-death).** Birth-death is defined for the asynchronous schedule (N 4.4) only.
In one elementary step, an individual $j$ is chosen to reproduce
with probability $w_j / \sum_l w_l$, and its offspring replaces an individual $i \in \mathcal N(j)$
chosen uniformly (probability $1/d_j$) (Lieberman, Hauert & Nowak 2005). The offspring has $j$'s
strategy, or mutates (N 4.5). For $s \ne x_i$,

$$
P(i \to s) = (1 - \mu) \sum_{j \in \mathcal N(i),\, x_j = s} \frac{w_j}{W d_j}
\;+\; \frac{\mu}{k - 1} \sum_{j \in \mathcal N(i)} \frac{w_j}{W d_j}, \qquad W = \sum_l w_l .
$$

**Definition 2.2 (Death-birth).** An individual $i$ that updates dies, and an individual
$j \in \mathcal N(i)$ chosen with probability $w_j / \sum_{l \in \mathcal N(i)} w_l$ reproduces
into the vacancy with its strategy (Ohtsuki, Hauert, Lieberman & Nowak 2006), or the offspring
mutates (N 4.5). As an individual rule (N 4.1), for $s \ne x_i$,

$$
r_i(s) = (1 - \mu) \sum_{j \in \mathcal N(i),\, x_j = s}
\frac{w_j}{\sum_{l \in \mathcal N(i)} w_l} + \frac{\mu}{k - 1} .
$$

The literature uses it asynchronously (one individual, chosen uniformly, dies per elementary
step). EGTtools also allows the synchronous and partially synchronous schedules of N 4.4, in which
every individual that updates is replaced at once from the same configuration.

An individual without neighbours is never replaced under BD and changes under DB only by mutation.

## 3. Closed forms

**Proposition 3.1 (BD on a complete graph).** With a complete structure (a well-mixed population)
of $N$ individuals, $i$ of strategy $a$ and $N - i$ of $b$,
$T^-(i)/T^+(i) = w_b / w_a = e^{-\beta (f_a - f_b)}$, so the fixation probability of one $a$
(F 2.1) is that of the pairwise comparison process, F 2.2.

**Proposition 3.2 (DB on a complete graph).** With a complete structure and $w_a, w_b$ the
weights when $i$ individuals hold $a$,

$$
T^+(i) = \frac{N - i}{N}\,\frac{i\,w_a}{i\,w_a + (N - i - 1)\,w_b}, \qquad
T^-(i) = \frac{i}{N}\,\frac{(N - i)\,w_b}{(i - 1)\,w_a + (N - i)\,w_b},
$$

since the individual that dies is not a candidate parent, and the fixation probability follows
from the birth-death formula of F 2.2.

**Theorem 3.3 (Isothermal theorem; Lieberman, Hauert & Nowak 2005).** Under BD with constant
fitness, every regular replacement graph gives the fixation probability of the Moran process,

$$
\rho = \frac{1 - 1/r}{1 - 1/r^N}, \qquad r = w_a / w_b .
$$

Structures that are not regular can amplify or suppress selection (the star amplifies it under
BD).

Under neutral selection ($\beta = 0$), a single mutant fixes with probability $1/N$ on any regular
replacement graph, under both rules.

## Implementations

The network engine is being rebuilt (NET-09 to NET-13); its BD and DB rules will be listed here when
they land, checked against these definitions and the exact chain of N 6.

## References

- Lieberman, E., Hauert, C. & Nowak, M. A. (2005). Evolutionary dynamics on graphs. *Nature*
  433(7023), 312–316.
- Ohtsuki, H., Hauert, C., Lieberman, E. & Nowak, M. A. (2006). A simple rule for the evolution of
  cooperation on graphs and social networks. *Nature* 441(7092), 502–505.
