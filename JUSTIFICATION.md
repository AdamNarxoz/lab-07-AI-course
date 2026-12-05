# JUSTIFICATION — which route, and why

All numbers below come from my notebook run (also in `results.json`). Unless said otherwise: γ = 0.95,
exact score from start stock 5 in the endless shop, 10 seeds (0–9), Q-learning with α = 0.5 decaying as
α / (1 + n / 50) and ε = 0.2 (the defaults, I did not change them), sweep with 30 episodes of 100 days per level.

## 1. What was held identical

**What I wrote and what was supplied.** I wrote three functions: `bellman_backup` (value iteration's
one-step lookahead Q(s, a) = R(s, a) + γ Σ P(s'|s, a) V(s')), `epsilon_greedy` (random legal order with
probability ε, otherwise the best legal order) and `q_update` (one Q-learning step toward
r + γ max Q(s', a') over legal a'). The shop, the drivers, the scorer and `compare_strategies` were supplied.

**Checks.** `check_bellman_backup` passed all three tests and `check_q_learning` passed all tests. They test
the shape and the numbers of the backup on small cases, that ε-greedy never picks an illegal order and picks
the greedy order about 80–90 % of the time with ε = 0.2, and that the update moves only one entry by the right
amount. They do **not** test that Q-learning converges on the full shop, or that my choice is good for
learning: that is only shown by the results in Parts 3–4.

**What was the same.** One shop object per table (`SHOP` with K = 0, `SHOP_K` with K = 100), one γ, one
scorer (`score_policy`) and the same 10 seeds for the two random routes. This is visible in Part 3 and 4b,
where one call to `compare_strategies` runs all three routes with the same arguments.

**What was not the same.** The data each route uses: value iteration uses the model and **0 days**; the sweep
used **33,000** simulated days; Q-learning used **100,000** days. Part 4c fixes this by giving the sweep and
Q-learning the same budget (with one exception: at 1,000 days the sweep needs at least 2,200).

## 2. Why each route behaves as it does

**Value iteration — Bellman optimality and contraction.** The Bellman optimality operator is a γ-contraction,
so repeating it converges to the unique optimal V*, and the greedy policy of V* is optimal. So I expected it to
reach the top score with zero noise. It did: 8,460.2 tenge at K = 0 (386 sweeps, 25,476 backups) and 7,123.3 at
K = 100 (25,146 backups), with 0 days of experience. **Where it stops:** it needs the full table P and R. If the
manager does not know the demand distribution, or the state space is very large (many products, delivery
delays), it cannot be used or becomes too slow.

**Order-up-to sweep — searching a restricted policy class.** The sweep can only find the best rule *of the
form* "fill up to S". Without a fixed cost this kind of rule is optimal for this type of inventory problem, so I
expected regret near zero at K = 0. It was 0.0 (it picked S = 4 on all 10 seeds, same as value iteration's
"order up to 4 when stock ≤ 3"). With a fixed delivery fee the best policy has an (s, S) shape: wait until stock is
low, then order a lot. A fill-up rule orders almost every day and pays the fee each time. So I expected the sweep
to lose, and it did: regret 352.1 at K = 100, and in Part 4a the regret grows with the fee (54.3 at K = 50, 983.3 at
K = 200, 2,864.5 at K = 400). **Where it stops:** whenever the optimal policy is not in the class it searches.

**Q-learning — stochastic approximation of the Bellman optimality equation.** Each day it moves one entry of Q
toward a sampled target. With every pair visited many times and a decaying step size, Q converges to Q*. So I
expected it to approach the optimum with more days, but with noise between seeds. At K = 0 with 100,000 days the
mean regret was 39.2 (score sd 41.5, worst seed 8,341.5 vs. 8,460.2); seed 0 found the exact optimum. At K = 100
the mean regret was 81.8 (sd 86.7). **Where it stops:** when days are few (Part 4c: regret 844.1 at 1,000 days),
when some states are rarely visited, or with a badly chosen step size (the README shows a constant α can get
worse with more days).

## 3. What was measured

**Conditions:** see the first paragraph. Everything is seeded, so running the notebook from top to bottom gives
the same numbers.

**Lecture shop (K = 0), 10 seeds:**

| route | score mean | sd | regret mean | days | backups |
|---|---|---|---|---|---|
| sweep | 8,460.2 | 0.0 | 0.0 | 33,000 | 0 |
| value iteration | 8,460.2 | – | 0.0 | 0 | 25,476 |
| Q-learning | 8,421.0 | 41.5 | 39.2 | 100,000 | 100,000 |

**Shop with fee K = 100, 10 seeds:**

| route | score mean | sd | min | regret mean | days |
|---|---|---|---|---|---|
| sweep | 6,771.2 | 0.0 | 6,771.2 | 352.1 | 33,000 |
| value iteration | 7,123.3 | – | 7,123.3 | 0.0 | 0 |
| Q-learning | 7,041.5 | 86.7 | 6,827.3 | 81.8 | 100,000 |

**Same days for both sample routes (K = 100, 10 seeds), regret in tenge:**

| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---|---|---|---|---|---|---|
| 1,000 | 844.1 | 339.8 | 1,330.3 | 2,200 | 370.9 | 540.3 |
| 3,000 | 330.4 | 286.2 | 905.5 | 2,200 | 370.9 | 540.3 |
| 10,000 | 136.0 | 152.5 | 490.8 | 9,900 | 370.9 | 540.3 |
| 30,000 | 81.1 | 64.5 | 233.2 | 29,700 | 352.1 | 352.1 |
| 100,000 | 81.8 | 86.7 | 296.0 | 99,000 | 352.1 | 352.1 |

**Why K = 100.** In Part 4a it is the smallest fee where the sweep loses clearly (regret 352.1, against 54.3 at
K = 50), and value iteration's policy is already different ("order up to 5 when stock ≤ 2" instead of a
fill-up-to-4 rule). It is also a realistic size: half the margin of one unit (200 tenge). A bigger fee would
make the sweep look even worse, which would not be a harder test.

**Why regret and the same seeds.** With a fee, scores can be close to zero or negative, so percentages do not
make sense; regret is "tenge lost against the best possible", which means the same thing in every shop. The same
seeds mean the routes see the same random demand, so a difference between routes is not just luck of the draw.

## 4. The choice, and what would reverse it

**Manager 1 — knows the demand distribution (has the table P).** I recommend **value iteration**. It got
regret 0.0 in both shops, with 0 real days and a run time of 0.01 s per run at K = 0 and 0.10 s at K = 100 (Q-learning took 4.52 s and 4.39 s per run). It beat the sweep by 352.1 tenge
at K = 100, and Q-learning by 81.8 tenge on average (up to 296.0 on the worst seed), while those routes used
33,000 and 100,000 days.

**Manager 2 — knows nothing about demand, only sees days that pass.** Value iteration cannot be used. Here I
recommend **Q-learning only if the shop has a delivery fee and the manager can afford many days** (or a good
simulator): from 3,000 days on its mean regret is below the sweep's (330.4 vs 370.9), and at 30,000 days it is
4 times smaller (81.1 vs 352.1). But even 3,000 days is about 8 years of a real shop, so in reality the manager
should first estimate demand from data and then use value iteration.

**What would change the choice:**
- **No delivery fee (K = 0):** the sweep is enough. It matched the optimum (regret 0.0) and is simple to explain.
- **Very small budget (≈1,000 days):** the sweep is safer: mean regret 370.9 and worst 540.3, against 844.1 and
  1,330.3 for Q-learning.
- **Demand changes over time:** a one-time value iteration becomes wrong; a learning method that keeps updating
  is better.
- **Huge state space:** exact value iteration becomes too slow, and approximate methods are needed.

## 5. What this comparison cannot settle

- **Only 10 seeds, one shop and one demand distribution.** At K = 100 with 100,000 days, Q-learning's sd (86.7) is
  bigger than its mean regret (81.8), so its exact level is uncertain. At 30,000 vs 100,000 days the means (81.1 vs
  81.8) differ by much less than the spread, so I cannot say that more days helped there.
- **The small budget results are close:** at 3,000 days Q-learning (330.4) vs the sweep (370.9) differ by 40.5
  tenge, while Q-learning's sd is 286.2. This difference is **not yet a finding**. The clear results are value
  iteration = optimum, and Q-learning beating the sweep at 10,000 days and more with a fee.
- **I did not tune Q-learning** (α, half-life, ε are defaults), and I tested only one alternative condition
  (K = 100 in detail). Other settings could change the budget where Q-learning wins.
- **Everything is simulated.** The "days" are simulator days, so the cost of real days is only an argument.

**What I would run next:** more seeds (for example 50) to make the small-budget ranking reliable; a few values of
ε and α; other fees (50, 200) and a different demand distribution. Because of this, my claim in section 4 is
strong for value iteration (exact, no noise) and only moderate for "Q-learning beats the sweep".

## 6. AI-use declaration

I used **Claude (Anthropic)** in this assignment. I used it to read the README and explain what the task asks,
to help write the three functions (`bellman_backup`, `epsilon_greedy`, `q_update`), and to help draft the text
of `DECOMPOSITION.md` and this file in English. I checked the code with the notebook's own checks
(`check_bellman_backup` and `check_q_learning`, both passed), ran the notebook myself, and checked that every
number here is the one my notebook printed. I can explain the principles used here: the Bellman optimality
backup and why it converges (γ-contraction), the Q-learning update and the role of ε-greedy exploration and a
decaying step size, and why an order-up-to rule is not optimal with a fixed delivery fee.
