# DECOMPOSITION — the task in named parts, before any code

**Task:** given the shop, get an ordering policy by three routes (order-up-to sweep, value iteration,
Q-learning), score all three by one rule, change one condition of the shop, and recommend one route in writing.

## 1. The subproblems

| # | Subproblem | What it does |
|---|---|---|
| S1 | **Shop definition** | Fixes the shop: capacity, prices, costs, demand, γ, start stock, delivery fee. Everything else reads it and never changes it. |
| S2 | **Model building** | Turns the shop into a transition table `P[a, s, s']` and an expected reward table `R[s, a]`, plus a mask of legal orders. Only value iteration and the scorer use it. |
| S3 | **Scoring rule** | Gives the exact expected discounted return of any policy from start stock 5 (endless shop, γ = 0.95). One number per policy, no noise. |
| S4 | **Route A: order-up-to sweep** | Simulates every level S = 0..10 for some episodes and picks the level with the best simulated return. |
| S5 | **Route B: value iteration** | Repeats the Bellman optimality backup on `P`, `R` until `V` stops moving, then takes the greedy policy. |
| S6 | **Route C: Q-learning** | Lives the shop day by day with ε-greedy choice and one sampled update per day, then takes the greedy policy of `Q`. |
| S7 | **Comparison** | Runs S4–S6 on the same shop, γ and seeds, scores each policy with S3, and reports regret, spread and cost. |
| S8 | **Condition change and budget study** | Repeats S7 with a delivery fee K > 0, and compares S4 and S6 with the same number of days. |
| S9 | **Recommendation** | Uses the numbers from S7–S8 and the principles behind the routes to choose one route for a stated manager. |

**Completeness and overlap.** A reader can check the set by following one policy from start to end: it
needs a shop (S1), is produced by one route (S4, S5 or S6), is scored (S3), is placed in a table (S7, S8) and
is used in the argument (S9). S2 is the only part that knows the probabilities, so model knowledge is in one
place. The three routes only *produce* policies and never score them; the scorer only *scores* and never
produces. So no part is done twice.

**Could the set be smaller?** S2 could be merged into S5, because value iteration is its main user. I keep
it apart because the scorer (S3) also needs the same table, and because the main difference between the
routes is *who is allowed to see the model*. Keeping S7 and S8 apart is a choice too: S8 is the same
comparison with new inputs, but it adds the budget question, which S7 does not ask.

## 2. Inputs, outputs and data flow

| # | Input | Output |
|---|---|---|
| S1 | numbers chosen by the task (fee K is my choice in S8) | `ShopParams` (frozen dataclass), `GAMMA: float = 0.95`, `SEEDS: tuple[int]` (10 seeds) |
| S2 | `ShopParams` | `p_next: ndarray (11, 11, 11)` as (actions, states, states); `reward: ndarray (11, 11)`; `mask: bool ndarray (11, 11)` |
| S3 | `ShopParams`, policy table `probs: ndarray (11, 11)`, `GAMMA` | `score: float` (tenge) |
| S4 | `ShopParams`, `GAMMA`, number of episodes, seed | best level `S: int`, its policy `(11, 11)`, days used `int` |
| S5 | `p_next`, `reward`, `mask`, `GAMMA`, tolerance | `V: (11,)`, `Q: (11, 11)`, greedy policy `(11, 11)`, number of sweeps and backups |
| S6 | `ShopParams` (only as a simulator), `GAMMA`, number of days, seed, α, half-life, ε | `Q: (11, 11)`, greedy policy `(11, 11)`, days used |
| S7 | policies from S4–S6, scores from S3 | table: score mean, sd, min, max, regret, env steps, backups, sec/run |
| S8 | S7 with `ShopParams(order_fixed_cost=K)`; list of day budgets | same table at fee K; regret per budget for S4 and S6 |
| S9 | tables from S7 and S8 | the recommendation in `JUSTIFICATION.md` |

**Data flow (in order):**

1. S1 → S2 (model) and S1 → S4, S6 (simulator).
2. S2 → S5 → policy B.  S4 → policy A.  S6 → policy C.
3. Policies A, B, C → S3 → scores.
4. Score of B = optimum. Regret = optimum − score. → S7.
5. Change K in S1, repeat steps 1–4, add the budget loop → S8.
6. S7 + S8 → S9.

**Can one part be built alone?** Yes: each route only needs its row of the table above and must return an
11 × 11 policy whose rows are distributions over *legal* orders. The scorer does not care which route made it.

**When the input is wrong or the result is not usable:**
- S1 rejects bad parameters (negative cost, demand that does not sum to 1).
- S2/S5: if `V` does not settle within the sweep limit, S5 reports it and its policy is not used as the optimum.
- S5/S6: an order that does not fit gets value −∞, so it is never chosen. If a policy still puts weight on an
  illegal order, the policy table rejects it with an error, and the route counts as failed.
- S6: with too few days some states are never visited; their row is the greedy pick from untouched values, and
  the high regret in S8 shows it. This is a result, not a crash.
- S3 only accepts valid policy tables.

## 3. Constraints, assumptions and the reason for the split

**Constraints:**
- S6 (Q-learning) **may not** use `P` or `R`. It only sees (s, a, r, s') from the simulator.
- S4 (sweep) may not use `P` either; it only simulates.
- S5 (value iteration) may use the model but uses **no days**.
- S7/S8 must hold the **same** shop, γ, scoring rule and seeds for every route. Only the route changes.
- All numbers in S9 must come from the notebook run.

**Assumptions:**
- Demand is the same every day and independent between days (matters for S2, S5, and for S6 to converge).
- Lead time is zero and lost sales are not backlogged, so the stock alone is a Markov state (matters for all routes).
- The shop never ends; a 100-day episode is truncated, not terminated, so Q-learning must still look ahead on
  the last day (matters for S6).
- The simulator is the true shop (matters for S4, S6 and for how S9 talks about "real days").

**Why this split.** It is split by *what each route is allowed to know*: model (S5), simulator only (S4, S6),
and a neutral judge (S3) that is the same for everyone. This makes the comparison fair by construction.

**Alternative I rejected:** "one block per route", where each route also scores its own policy (for example
the sweep reports its simulated return, Q-learning reports its average reward). I rejected it because the
routes would be judged by different rules, with different noise, and the table would not compare like with like.

**The assumption that would hurt most if wrong:** that the simulator (and the table `P`) is the real shop. If
real demand is different or changes over time, value iteration's "exact optimum" is optimal only for the wrong
shop, and the days used by the sweep and Q-learning in simulation tell us little about real days.
