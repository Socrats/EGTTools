# Birth-death and death-birth processes

This page specifies the birth-death (BD) and death-birth (DB) Moran processes on a graph, and the
closed-form results used to check them. The network framework they run in (graphs, interaction
schemes, fitness, mutation, the exact chain) is on [the networks page](networks.md) (cited as
N 2.3, N 3.5, ...); fixation probabilities are defined on [the fixation page](fixation.md) (F 2.1,
F 2.2). `tests/test_network_reference.py` checks the transcription in `tests/network_reference.py`
against every result below.

## 1. Weights

**Definition 1.1 (Reproductive weight).** A node with fitness $f_i$ (N 2.3) has weight
$w_i = e^{\beta f_i}$, with $\beta \ge 0$ the intensity of selection ($\beta = 0$ is neutral). The
weights are computed relative to the largest fitness; only their ratios matter.

## 2. Update rules

**Definition 2.1 (Birth-death).** In one elementary step, a node $j$ is chosen to reproduce with
probability $w_j / \sum_l w_l$, and its offspring replaces a neighbour $i$ of $j$ chosen uniformly
(probability $1/d_j$) (Lieberman, Hauert & Nowak 2005). The replaced node takes $j$'s strategy, or
mutates (N 3.5). For $s \ne x_i$,

$$
P(i \to s) = (1 - \mu) \sum_{j \in \mathcal N(i),\, x_j = s} \frac{w_j}{W d_j}
\;+\; \frac{\mu}{k - 1} \sum_{j \in \mathcal N(i)} \frac{w_j}{W d_j}, \qquad W = \sum_l w_l .
$$

**Definition 2.2 (Death-birth).** In one elementary step, a node $i$ chosen uniformly dies, and a
neighbour $j$ of $i$ chosen with probability $w_j / \sum_{l \in \mathcal N(i)} w_l$ fills the place
with its strategy (Ohtsuki, Hauert, Lieberman & Nowak 2006), or the new individual mutates (N 3.5).
For $s \ne x_i$,

$$
P(i \to s) = \frac{1}{N}\left[(1 - \mu) \sum_{j \in \mathcal N(i),\, x_j = s}
\frac{w_j}{\sum_{l \in \mathcal N(i)} w_l} + \frac{\mu}{k - 1}\right] .
$$

A node without neighbours is never replaced under BD and never changes under DB except by mutation.

## 3. Closed forms

**Proposition 3.1 (BD on a complete graph).** On the complete graph with $N$ nodes and $i$ nodes of
strategy $a$ among $b$, $T^-(i)/T^+(i) = w_b / w_a = e^{-\beta (f_a - f_b)}$, so the fixation
probability of one $a$ (F 2.1) is that of the pairwise comparison process, F 2.2.

**Proposition 3.2 (DB on a complete graph).** With $w_a, w_b$ the weights at $i$ nodes of $a$,

$$
T^+(i) = \frac{N - i}{N}\,\frac{i\,w_a}{i\,w_a + (N - i - 1)\,w_b}, \qquad
T^-(i) = \frac{i}{N}\,\frac{(N - i)\,w_b}{(i - 1)\,w_a + (N - i)\,w_b},
$$

since the dying node is not a candidate parent, and the fixation probability follows from the
birth-death formula of F 2.2.

**Theorem 3.3 (Isothermal theorem; Lieberman, Hauert & Nowak 2005).** Under BD with constant
fitness, every regular graph has the fixation probability of the Moran process,

$$
\rho = \frac{1 - 1/r}{1 - 1/r^N}, \qquad r = w_a / w_b .
$$

Graphs that are not regular can amplify or suppress selection (the star amplifies it under BD).

Under neutral selection ($\beta = 0$), a single mutant fixes with probability $1/N$ on any regular
graph, under both rules.

## Implementations

The network engine is being rebuilt (NET-09 to NET-13); its BD and DB rules will be listed here when
they land, checked against these definitions and the exact chain of N 5.

## References

- Lieberman, E., Hauert, C. & Nowak, M. A. (2005). Evolutionary dynamics on graphs. *Nature*
  433(7023), 312–316.
- Ohtsuki, H., Hauert, C., Lieberman, E. & Nowak, M. A. (2006). A simple rule for the evolution of
  cooperation on graphs and social networks. *Nature* 441(7092), 502–505.
