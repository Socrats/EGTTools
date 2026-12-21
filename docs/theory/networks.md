# Evolutionary dynamics in structured populations

This page specifies evolutionary dynamics in a structured population: the population of
individuals, the structure that says how they interact, how an individual's fitness is computed,
the update rules, the gradient of selection, and the exact Markov chain over configurations used to
verify them. The birth-death and death-birth rules
are on [their own page](moran.md) (cited as M 2.1, ...); the well-mixed process is on
[the pairwise comparison page](pairwise_comparison.md) (PC 3.1, ...). `tests/network_reference.py`
transcribes every definition, and `tests/test_network_reference.py` checks it against known results.

## 1. Population

**Definition 1.1 (Population).** The population is a set of $N$ individuals, labelled
$0, \dots, N-1$, each holding one of $k$ strategies. A configuration
$\mathbf x = (x_0, \dots, x_{N-1})$ gives every individual's strategy, and $\mathbf n(\mathbf x)$
counts the individuals of each strategy. The population does not depend on how its individuals
interact.

**Definition 1.2 (Actions).** Payoffs depend on the actions individuals take. By default an
individual's action is its strategy. A game may instead resolve every individual's action from the
configuration and the structure before payoffs are computed, $\mathbf y = R(\mathbf x)$ (for
example, a strategy that contributes only if enough of the individuals it interacts with do, or one
that acts on information spread through the structure). The update rules copy strategies, not
actions.

## 2. Structure

**Definition 2.1 (Population structure).** The structure says how the individuals interact. It
consists of two simple undirected graphs over the individuals (Ohtsuki, Pacheco & Nowak 2007):

- the *interaction graph*, whose neighbourhoods $\mathcal N_I(i)$ define with whom individual $i$
  plays (Definition 2.2);
- the *replacement graph*, whose neighbourhoods $\mathcal N(i)$, with degrees $d_i$, define whose
  strategy $i$ can adopt, or whom $i$'s offspring can replace (Section 4).

By default both are the same graph. A complete graph gives a homogeneous, well-mixed population (the
setting of the pairwise comparison page); other graphs give heterogeneous populations. The structure
can change while the population stays the same (for example, by rewiring); this page treats a fixed
structure.

**Definition 2.2 (Interaction schemes).** A group is a set of individuals that play one game
together. On the interaction graph, the scheme fixes the groups individual $i$ belongs to:

- *edges*: one group of two, $\{i, j\}$, for every $j \in \mathcal N_I(i)$ (pairwise games;
  Santos & Pacheco 2005);
- *focal group*: the single group $\{i\} \cup \mathcal N_I(i)$;
- *centred groups*: the groups $g_c = \{c\} \cup \mathcal N_I(c)$ centred on $i$ itself and on each
  $c \in \mathcal N_I(i)$ (Santos, Santos & Pacheco 2008).

## 3. Fitness

**Definition 3.1 (Group payoff).** A game gives, for the action counts of a group (all its members
included), the payoff $a_y(\mathbf c)$ of each action $y$ present.

**Definition 3.2 (Fitness).** The fitness of individual $i$ aggregates its payoffs over its groups,

$$
f_i = \mathcal A\big(\{\, a_{y_i}(\mathbf c_g) : g \ni i \,\}\big),
$$

with an aggregation operator $\mathcal A$: sum, mean, median, maximum, minimum, or one defined by
the user. The defaults are the sum for pairwise games, which gives the accumulated payoff
$\sum_{j \in \mathcal N_I(i)} A_{y_i y_j}$ (Santos & Pacheco 2005), and the mean for group games
(Santos, Santos & Pacheco 2008). An individual in no group has fitness 0.

## 4. Update rules and schedules

An update rule says what an individual adopts when it updates; a schedule says which individuals
update at once. The two are chosen separately (Huberman & Glance 1993; Grilo & Correia 2011). Role
models and parents are taken from the replacement graph.

**Definition 4.1 (Individual update rule).** A rule gives, for an individual $i$ that updates, the
probability $r_i(s)$ of adopting each strategy $s \ne x_i$, from the current configuration; with
probability $1 - \sum_{s \ne x_i} r_i(s)$ it keeps $x_i$.

**Definition 4.2 (Pairwise comparison).** Individual $i$ picks $j \in \mathcal N(i)$ uniformly and
adopts $x_j$ with probability $\phi(f_i, f_j)$, the Fermi function of PC 3.1 (Szabó & Tőke 1998;
Szabó & Fáth 2007):

$$
r_i(s) = (1 - \mu)\,\frac{1}{d_i} \sum_{j \in \mathcal N(i),\, x_j = s} \phi(f_i, f_j)
+ \frac{\mu}{k - 1} .
$$

**Definition 4.3 (Linear-proportional imitation).** Individual $i$ picks $j \in \mathcal N(i)$
uniformly and, if $f_j > f_i$, adopts $x_j$ with probability $(f_j - f_i)/(\max(n_i, n_j)\, D)$.
Here $n_i$ is the number of payoffs summed into $f_i$ (its number of groups on the interaction graph
when payoffs are summed, 1 for the other aggregations), and $D$ is the payoff range of the game: the
largest minus the smallest payoff over the group compositions that can occur, with 0 included when
payoffs are summed or some individual is in no group (its fitness is 0). With pairwise games on
edges, summed payoffs and one graph, $n_i = d_i$ and this is the rule of Santos, Pacheco & Lenaerts
(2006). A custom aggregation needs an explicit $D$.

Death-birth (M 2.2) is also an individual rule: the individual that updates is the one that dies.
Birth-death (M 2.1) is not: one event couples the individual that reproduces and the one it
replaces, so it is defined only for the asynchronous schedule.

**Definition 4.4 (Schedules).**

- *Asynchronous*: in each elementary step one individual, chosen uniformly, updates, so
  $P(i \to s) = r_i(s) / N$; a generation is $N$ elementary steps.
- *Synchronous*: every individual updates at once from the same configuration, independently;
  a generation is one such update.
- *Partially synchronous* with rate $\alpha \in (0, 1]$: in each update every individual updates
  independently with probability $\alpha$ (Grilo & Correia 2011); $\alpha = 1$ is synchronous.

**Definition 4.5 (Mutation).** In every rule, the individual being updated takes, with probability
$\mu$, a strategy chosen uniformly among the $k - 1$ other strategies instead of the one the rule
selects.

## 5. Gradient of selection

**Definition 5.1 (Gradient).** The gradient of selection at a configuration is the expected change
of the strategy counts in one update,

$$
\mathbf G(\mathbf x) = \sum_i \sum_{s \ne x_i} P(i \to s)\,(\mathbf e_s - \mathbf e_{x_i}) ,
$$

per elementary step under the asynchronous schedule and per update otherwise, where
$P(i \to s)$ is the probability that individual $i$ switches to $s$ in that update. It includes
mutation.

**Definition 5.2 (Average gradient of selection).** For a count vector $\mathbf n$, the average
gradient is the mean of $\mathbf G$ over the configurations with those counts, weighted by how
often the process visits them (Pinheiro, Pacheco & Santos 2012). Over the stationary distribution
$\pi$ of Definition 6.2,
$\bar{\mathbf G}(\mathbf n) = \sum_{\mathbf n(\mathbf x) = \mathbf n} \pi(\mathbf x)\,\mathbf G(\mathbf x)
\,/\, \sum_{\mathbf n(\mathbf x) = \mathbf n} \pi(\mathbf x)$.

## 6. The exact chain

**Definition 6.1 (Configuration chain).** The process is a Markov chain on the $k^N$ configurations,
with the transition probabilities of Section 4: under the asynchronous schedule
$P(\mathbf x \to \mathbf x')$ is $P(i \to s)$ when $\mathbf x'$ differs from $\mathbf x$ only in
individual $i$, which holds $s$; under the other schedules it is the product over individuals of
their own update probabilities.

**Definition 6.2 (Stationary distribution and strategy frequencies).** With $\mu > 0$ the chain has
a unique stationary distribution $\pi$; the long-run frequency of each strategy is
$\sum_{\mathbf x} \pi(\mathbf x)\,\mathbf n(\mathbf x) / N$.

**Definition 6.3 (Fixation probability).** With $\mu = 0$ the homogeneous configurations are
absorbing. The fixation probability of $a$ in a population of $b$ is the probability that, when one
individual chosen uniformly among $b$ residents switches to $a$, the process reaches the
homogeneous configuration of $a$.

For small populations these quantities are computed exactly from the chain, which is how the
network engine is verified.

## Implementations

The network engine is being rebuilt (NET-09 to NET-13). Its functions will be listed here when they
land, each checked against these definitions and against the exact chain of Section 6.

## References

- Grilo, C. & Correia, L. (2011). Effects of asynchronism on evolutionary games. *Journal of
  Theoretical Biology* 269(1), 109–122.
- Huberman, B. A. & Glance, N. S. (1993). Evolutionary games and computer simulations. *PNAS*
  90(16), 7716–7718.
- Ohtsuki, H., Pacheco, J. M. & Nowak, M. A. (2007). Evolutionary graph theory: breaking the
  symmetry between interaction and replacement. *Journal of Theoretical Biology* 246(4), 681–694.
- Pinheiro, F. L., Pacheco, J. M. & Santos, F. C. (2012). From local to global dilemmas in social
  networks. *PLoS ONE* 7(2), e32114.
- Santos, F. C. & Pacheco, J. M. (2005). Scale-free networks provide a unifying framework for the
  emergence of cooperation. *Physical Review Letters* 95(9), 098104.
- Santos, F. C., Pacheco, J. M. & Lenaerts, T. (2006). Evolutionary dynamics of social dilemmas in
  structured heterogeneous populations. *PNAS* 103(9), 3490–3494.
- Santos, F. C., Santos, M. D. & Pacheco, J. M. (2008). Social diversity promotes the emergence of
  cooperation in public goods games. *Nature* 454(7201), 213–216.
- Szabó, G. & Fáth, G. (2007). Evolutionary games on graphs. *Physics Reports* 446(4–6), 97–216.
- Szabó, G. & Tőke, C. (1998). Evolutionary prisoner's dilemma game on a square lattice.
  *Physical Review E* 58(1), 69–73.
