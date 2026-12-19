# Mathematics & Academic References

This document formalizes every algorithm implemented in the POMDP-64 engine (`engine/src/pomdp64.cpp`), evaluation pipeline (`eval/evolution_extractor.py`), and benchmarking/tuning suite (`tests/benchmark/`), using the exact equations coded in the repository.

---

## 1. Partially Observable Game Formulation

ScoutBlindchess is modeled as a finite, zero-sum, two-player **Partially Observable Markov Decision Process (POMDP)** (Kaelbling et al., 1998) extended to an alternating imperfect-information game:

$$
\mathcal{G} = (\mathcal{S}, \mathcal{A}, \mathcal{T}, \mathcal{O}, \Omega, \mathcal{R})
$$

- **State ($s \in \mathcal{S}$):** 12 piece bitboards `pieces[2][6]` (2 colors × 6 piece types, each a 64-bit integer) plus packed `metadata` (side to move, castling rights, en passant square and validity flag).
- **Two-phase turn actions ($a \in \mathcal{A}$):**
  - *Scout action* $(q, q)$ encoded as $65q$ for a friendly square $q \in \{0, \dots, 63\}$; budget $k \in [1, 16]$ (default $k = 3$).
  - *Move action* $(u, v)$ encoded as $64u + v \in [0, 4095]$ restricted to pieces scouted on the current turn.
- **Observation ($\Omega(s, c, V)$):** `make_observation_state` masks enemy bitboards by the active visibility bitmask $V \subseteq \{0, \dots, 63\}$ and strips hidden metadata (castling/EP bits) so the search engine never leaks hidden state:

$$
\mathrm{obs.pieces}[c][p] = s.\mathrm{pieces}[c][p], \qquad \mathrm{obs.pieces}[\bar{c}][p] = s.\mathrm{pieces}[\bar{c}][p] \ \& \ V
$$

Rendered to an $8 \times 8$ `int8` tensor with `-128` for fog, `0` for empty, $+(p + 1)$ for White, and $-(p + 1)$ for Black.

- **Terminal Reward ($\mathcal{R}$):**

$$
R(s, c) = \begin{cases}
+1 & \text{if } s.\mathrm{pieces}[\bar{c}][\mathrm{KING}] = 0 \\
-1 & \text{if } s.\mathrm{pieces}[c][\mathrm{KING}] = 0 \\
\tanh\left(\frac{Q(s, c)}{\tau_{\mathrm{eval}}}\right) & \text{at search horizon}
\end{cases}
$$

where $Q(s, c)$ is the root-perspective quiescence evaluation and $\tau_{\mathrm{eval}}$ is `eval_tanh_scale`.

---

## 2. Auxiliary SIR Particle Filtering & Belief Diffusion

To maintain a consistent belief distribution $b_t(s) \approx P(s_t \mid o_{1:t}, a_{1:t-1})$ without enumerating intractable chess histories, the engine uses an **Auxiliary Sequential Importance Resampling (APF/SIR)** particle filter (Pitt & Shephard, 1999) over a dynamic bank of size $N \in [N_{\min}, N_{\max}]$ driven by `dark_tiles * max(1, hidden_enemy)`.

### 2.1 Stage-1 Auxiliary Pre-Selection

When the opponent has moved since the previous update, each particle $x_t^{(i)}$ with weight $w_t^{(i)}$ is scored against the newly observed squares via enemy-piece mismatch count $m_i$:

$$
m_i = \sum_{p=0}^{5} \mathrm{popcount}\big((o_p \ \& \ V) \ \& \ \neg(x_p^{(i)} \ \& \ V)\big)
$$

$$
w_i^{(1)} = \begin{cases}
0 & \text{if visible enemy King unreachable in } \le 2 \text{ steps} \\
\max\left(10^{-7},\ w_t^{(i)} \cdot \delta^{m_i}\right) & \text{otherwise}
\end{cases}
$$

where $\delta$ is `apf_mismatch_decay`. Particles are systematically resampled according to normalized Stage-1 weights.

### 2.2 Transition Propagation & Stage-2 Likelihood

Each particle propagates one opponent move sampled from a chess-prior weighted distribution (`score_prior_move`), boosted by `obs_match_boost` when landing on a newly matching observed square. After enforcing hard consistency against the multi-ply observation ledger (`belief_state_valid`) and alive piece counts:

$$
w_i^{(2)} = \max\left(10^{-6},\ w_i \cdot \lambda^{h_i}\right)
$$

where $h_i$ counts friendly heavy pieces (Queen/Rook) attacked and undefended in particle $i$ and $\lambda$ is `belief_high_value_likelihood`.

### 2.3 Resampling, Roughening & Rejuvenation

Weights are normalized ($\tilde{w}_i = w_i^{(2)} / \sum_j w_j^{(2)}$). The **effective sample size** is:

$$
N_{\mathrm{eff}} = \frac{1}{\sum_{i=1}^{N} \tilde{w}_i^2}
$$

Whenever $N_{\mathrm{eff}} < \tau_{\mathrm{sir}} \cdot N$ (`sir_resample_threshold`), systematic resampling draws $N$ particles. Duplicate particle hashes are mutated by a fog-only legal move (*roughening*), and $N / d_{\mathrm{rejuv}}$ slots (`sir_rejuv_divisor`) are replaced with fresh direct samples to prevent particle impoverishment.

### 2.4 Direct Initialization & Kinematic Diffusion

Direct sampling enforces:

- Kinematic reachability (`is_kinematically_reachable`) using precomputed BFS knight distances and Chebyshev king distances.
- Castling priors once $\mathrm{ply} \ge$ `castle_sample_min_ply`.
- Random-walk diffusion over unobserved squares for $T$ steps, biased by `diffusion_knight_mult` and `diffusion_pawn_mult`:

$$
T = \min\left(B_{\mathrm{rem}},\ \min\left(16,\ T_0 + \left\lfloor \frac{\mathrm{ply}}{d_{\mathrm{ply}}} \right\rfloor + (a \bmod 3)\right)\right)
$$

*(Note: The $\min(16, \dots)$ clamp prevents late-game random-walk latency drift in unbounded-ply games.)*

---

## 3. Outcome-Coupled Active Sensing (VOI Scouting)

For each candidate scout square $q$ and particle subset $\{x^{(1)}, \dots, x^{(M)}\}$ where $M = \min(\mathrm{scout\_sample\_cap}, N)$, the engine computes a composite **Value of Information (VOI)** score.

### 3.1 Normalized Shannon Entropy Reduction

Partition particles into observation-equivalence buckets $b$ based on the typed enemy-piece signature revealed along $q$'s vision mask (Shannon, 1948):

$$
p_b = \frac{|b|}{M}
$$

$$
\Delta \hat{H}(q) = \mathrm{clip}_{[0,1]}\left(\frac{\ln M + \sum_b p_b \ln \max(p_b, 10^{-12})}{\ln M}\right)
$$

### 3.2 Outcome-Coupled Divergence Utility

Pure entropy treats revealing a distant pawn identically to uncovering an attacking queen. Each bucket $b$ aggregates immediate reveal value and enemy-piece king proximity ($d_{\infty} \le 3$):

$$
\bar{v}_b = \frac{1}{|b|} \sum_{i \in b} \left(v_{\mathrm{reveal}}(i) + 0.8 \cdot v_{\mathrm{king\_danger}}(i)\right), \qquad \bar{v} = \sum_b p_b \bar{v}_b
$$

$$
U_{\mathrm{div}}(q) = \min\left(C_{\mathrm{div}},\ \sum_b p_b \left|\bar{v}_b - \bar{v}\right|\right)
$$

### 3.3 Composite VOI & Softmax Policy

$$
\mathrm{VOI}(q) = w_{\mathrm{new}} |\Delta V_q| + w_H \Delta \hat{H}(q) + U_{\mathrm{div}}(q) + w_{\mathrm{hm}} s_{\mathrm{hm}} \sum_{r \in \Delta V_q,\ \hat{p}_{\mathrm{risk}}(r) \ge \theta_{\mathrm{risk}}} \hat{p}_{\mathrm{risk}}(r) + \mathrm{structural\ bonuses} - \mathrm{penalties}
$$

where $\hat{p}_{\mathrm{risk}}(r) = \frac{1}{M}\sum_{i=1}^{M} \mathbf{1}[\text{enemy attacks } r \text{ in } x^{(i)}]$. The chosen scout is sampled via Boltzmann exploration:

$$
P(q) = \frac{\exp\left((\mathrm{VOI}(q) - \max_{q'} \mathrm{VOI}(q')) / T_{\mathrm{scout}}\right)}{\sum_{q''} \exp\left((\mathrm{VOI}(q'') - \max_{q'} \mathrm{VOI}(q')) / T_{\mathrm{scout}}\right)}
$$

---

## 4. Game-Theoretic Search: ISMCTS + GRAVE + Root DCFR

### 4.1 Single-Observer ISMCTS with UCB1-Tuned

Each iteration determinizes a world $x = \mathrm{belief\_samples}[t \bmod |\mathrm{belief\_samples}|]$ (Cowling et al., 2012) and tracks per-node availability counts $N_{\mathrm{avail}}(v)$ (iterations in which child $v$ was legal when its parent was visited). For visited child $v$ with visits $n_v$, empirical mean $\hat{\mu}_v$, and empirical variance:

$$
\hat{\sigma}_v^2 = \max\left(0,\ \frac{\sum r^2}{n_v} - \hat{\mu}_v^2\right)
$$

the UCB1-Tuned variance bound and selection score (Auer et al., 2002) are:

$$
B_v = \min\left(0.25,\ \hat{\sigma}_v^2 + \sqrt{\frac{2 \ln N_{\mathrm{avail}}(v)}{n_v}}\right)
$$

$$
\mathrm{UCB}_{\mathrm{tuned}}(v) = (1 - \beta_v)\hat{\mu}_v + \beta_v \hat{\mu}_v^{\mathrm{AMAF}} + c \sqrt{\frac{\ln N_{\mathrm{avail}}(v)}{n_v} \cdot B_v} - \lambda_{\mathrm{var}} \hat{\sigma}_v
$$

where $c$ is `bsmcme_c` and $\lambda_{\mathrm{var}}$ is `bsmcme_variance_pen`.

### 4.2 GRAVE / RAVE Blending

When node $v$ lacks local AMAF statistics, it inherits sibling AMAF statistics from the nearest ancestor with visits $\ge$ `grave_ref_threshold` (Cazenave, 2015), falling back to global move history. The blending schedule (Gelly & Silver, 2011) is:

$$
\beta_v = \sqrt{\frac{k_{\mathrm{rave}}}{3 n_v + k_{\mathrm{rave}}}}
$$

AMAF updates run in $O(1)$ per sibling using per-iteration integer stamp arrays `stamp_color[4096]` and `stamp_opp[4096]`.

### 4.3 Root Discounted CFR (DCFR) & Strategy Purification

At the root action set $\mathcal{A}_0$, the engine maintains cumulative regrets $R_t(a)$ and weighted strategy sums $\bar{S}_t(a)$ following Discounted CFR (Brown & Sandholm, 2019) with optimistic prediction:

$$
\tilde{R}_t(a) = \max\left(0,\ R_{t-1}(a) + \eta_{\mathrm{opt}} \cdot r_{t-1}(a)\right), \qquad \sigma_t(a) = \frac{\tilde{R}_t(a)}{\sum_{a'} \tilde{R}_t(a')}
$$

(uniform if the denominator is $0$). After obtaining rollout reward $r_t$ for sampled action $a_t$, let $u_t(a) = r_t$ for $a = a_t$ and the node's empirical mean $Q(a)$ otherwise, with baseline $\bar{u}_t = \sum_a \sigma_t(a) u_t(a)$:

$$
r_t(a) = u_t(a) - \bar{u}_t
$$

$$
R_t(a) = \max\left(0,\ R_{t-1}(a) + r_t(a)\right) \cdot \frac{t^\alpha}{t^\alpha + 1}
$$

$$
\bar{S}_t(a) = \bar{S}_{t-1}(a) \cdot \left(\frac{t}{t + 1}\right)^\gamma + \sigma_t(a)
$$

Final action selection purifies low-probability noise: only safe actions satisfying $\bar{S}_T(a) \ge \theta_{\mathrm{purify}} \max_{a'} \bar{S}_T(a')$ retain positive sampling probability.

---

## 5. Tapered Evaluation & Quiescence

Leaf states are evaluated with tapered PeSTO piece-square tables interpolated by game phase:

$$
\phi = \min\left(24,\ \sum_{p=0}^{5} w_p \left(n_p^{\mathrm{W}} + n_p^{\mathrm{B}}\right)\right), \qquad w = [0, 1, 1, 2, 4, 0]
$$

$$
E_{\mathrm{pos}}(s, c) = \Delta M + \frac{\phi \cdot \mathrm{PST}_{\mathrm{mg}} + (24 - \phi) \cdot \mathrm{PST}_{\mathrm{eg}}}{24} + 12(\mathrm{cov}_c - \mathrm{cov}_{\bar{c}}) + E_{\mathrm{king}} + E_{\mathrm{pawn}}
$$

Visibility-asymmetric terms (`evaluate_state_vis`) subtract `exposure_penalty` for friendly heavy pieces visibly hanging to the opponent and add `hidden_attack_bonus` for unseen friendly pieces attacking undefended enemy targets. Leaf rollouts run a negamax delta-pruned quiescence search over captures and promotions up to `quiescence_depth` with margin `quiescence_delta_margin`.

---

## 6. Constrained Optimization & Statistical Evaluation

### 6.1 Maximin Latin Hypercube Sampling (`joint_tuner.py`)

Samples $n$ points maximizing the minimum pairwise Euclidean distance in $[0, 1]^D$ (Morris & Mitchell, 1995), then projects onto the feasible manifold:

- Strict material ordering ($P + 120 \le N \le B$, $B + 90 \le R$, $R + 250 \le Q$),
- Isotonic pawn advancement via cumulative maximum ($b_1 \le b_2 \le \dots \le b_6$),
- Ordered SIR bank capacities ($N_{\min} \le N_{\mathrm{mid}} \le N_{\max}$).

*(Note: `JOINT_PARAM_SPACE` defines 63 coordinates; legacy docstrings reference 58-D.)*

### 6.2 Second-Order Response Surface & Exact LOOCV

With design matrix $\Phi = [X,\ X_i \odot X_j]$ and dual ridge kernel $K = \Phi \Phi^\top + \lambda I$:

$$
\alpha_{\mathrm{dual}} = K^{-1} y, \qquad \hat{\beta} = \Phi^\top \alpha_{\mathrm{dual}}
$$

$$
e_i^{\mathrm{LOO}} = \frac{(\alpha_{\mathrm{dual}})_i}{(K^{-1})_{ii}}, \qquad R^2_{\mathrm{LOO}} = 1 - \frac{\sum_i (e_i^{\mathrm{LOO}})^2}{\sum_i y_i^2}
$$

### 6.3 Antithetic CRN-SPSA + Polyak-Ruppert Averaging

At step $k$ with Rademacher perturbation $\Delta_k \in \{-1, +1\}^D$, gain $a_k = a_0 / (A + k)^{0.602}$, and perturbation size $c_k = c_0 / k^{0.101}$ (Spall, 1998):

$$
\hat{g}_k = \frac{2\hat{w}_k^+ - 1}{2 c_k} \Delta_k, \qquad \theta_{k+1} = \mathrm{clip}_{[0,1]}\left(\theta_k + a_k \hat{g}_k\right)
$$

Color-swapped matches share identical random seeds (common random numbers) to cut gradient variance. Final parameters average the last 30% of iterates (Polyak & Juditsky, 1992).

### 6.4 Trinomial Wald SPRT (`joint_tuner.py`)

Tests $H_1: \mathrm{Elo} = e_1$ vs $H_0: \mathrm{Elo} = e_0$ with target scores $s_m = (1 + 10^{-e_m / 400})^{-1}$, empirical score $\hat{s} = \hat{w} + 0.5\hat{d}$, and trinomial variance $\hat{v} = \hat{w}(1 - \hat{s})^2 + \hat{d}(0.5 - \hat{s})^2 + \hat{l}\hat{s}^2$ (Wald, 1945):

$$
\mathrm{LLR} = n \cdot \frac{(s_1 - s_0)(2\hat{s} - s_0 - s_1)}{2\hat{v}}
$$

Decision bounds are $\ln(\beta / (1 - \alpha))$ (accept $H_0$) and $\ln((1 - \beta) / \alpha)$ (accept $H_1$).

### 6.5 Bradley-Terry MLE with White Advantage (`evolution_extractor.py`)

Models White-side win probability with global first-move factor $\alpha$, solved via Minorization-Maximization (Hunter, 2004):

$$
P(i \text{ beats } j \text{ as White}) = \frac{\alpha \gamma_i}{\alpha \gamma_i + \gamma_j}, \qquad \mathrm{Elo}_i = 1500 + \frac{400}{\ln 10} \ln \gamma_i
$$

### 6.6 Glicko-2 (`evolution_extractor.py`)

Tracks rating $r$, deviation $\mathrm{RD}$, and volatility $\sigma$ with the Illinois root-finding update on scale $173.7178$ (Glickman, 2012).

### 6.7 Confidence Intervals & Belief Calibration (`metrics.py`)

**Wilson 95% score interval** (Wilson, 1927):

$$
\frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1 - \hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
$$

**Brier proper scoring rule** (Brier, 1950), where $y_q = 1 / |T|$ for surviving hidden piece squares $T$:

$$
\mathrm{BS} = \sum_{q=0}^{63} (p_q - y_q)^2
$$

**Shannon entropy (bits):**

$$
H(p) = -\sum_{q:\ p_q > 0} p_q \log_2 p_q
$$

---

## 7. References

1. Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time Analysis of the Multiarmed Bandit Problem*. Machine Learning, 47(2–3), 235–256.
2. Brier, G. W. (1950). *Verification of Forecasts Expressed in Terms of Probability*. Monthly Weather Review, 78(1), 1–3.
3. Brown, N., & Sandholm, T. (2019). *Solving Imperfect-Information Games via Discounted Regret Minimization*. Proceedings of the AAAI Conference on Artificial Intelligence, 33(01), 1829–1836.
4. Cazenave, T. (2015). *Generalized Rapid Action Value Estimation*. Proceedings of the 24th International Joint Conference on Artificial Intelligence (IJCAI), 754–760.
5. Cowling, P. I., Powley, E. J., & Whitehouse, D. (2012). *Information Set Monte Carlo Tree Search*. IEEE Transactions on Computational Intelligence and AI in Games, 4(2), 120–143.
6. Friederich, R. *PeSTO's Evaluation Function* (tapered middlegame/endgame piece-square tables). Chess Programming Wiki.
7. Gelly, S., & Silver, D. (2011). *Monte-Carlo Tree Search and Rapid Action Value Estimation in Computer Go*. Artificial Intelligence, 175(11), 1856–1875.
8. Glickman, M. E. (2012). *Example of the Glicko-2 System*. Technical report, Boston University.
9. Hunter, D. R. (2004). *MM Algorithms for Generalized Bradley-Terry Models*. Annals of Statistics, 32(1), 384–406.
10. Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). *Planning and Acting in Partially Observable Stochastic Domains*. Artificial Intelligence, 101(1–2), 99–134.
11. Morris, M. D., & Mitchell, T. J. (1995). *Exploratory Designs for Computational Experiments*. Journal of Statistical Planning and Inference, 43(3), 381–402.
12. Pitt, M. K., & Shephard, N. (1999). *Filtering via Simulation: Auxiliary Particle Filters*. Journal of the American Statistical Association, 94(446), 590–599.
13. Polyak, B. T., & Juditsky, A. B. (1992). *Acceleration of Stochastic Approximation by Averaging*. SIAM Journal on Control and Optimization, 30(4), 838–855.
14. Shannon, C. E. (1948). *A Mathematical Theory of Communication*. Bell System Technical Journal, 27(3), 379–423.
15. Spall, J. C. (1998). *Implementation of the Simultaneous Perturbation Algorithm for Stochastic Optimization*. IEEE Transactions on Automatic Control, 43(9), 1192–1204.
16. Wald, A. (1945). *Sequential Tests of Statistical Hypotheses*. Annals of Mathematical Statistics, 16(2), 117–186.
17. Wilson, E. B. (1927). *Probable Inference, the Law of Succession, and Statistical Inference*. Journal of the American Statistical Association, 22(158), 209–212.