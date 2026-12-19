# Project Origin: The Blindfolded General

> *"We must imagine the units moving in real time… like a game of chess being played blindfolded."*  
> — Ikta Solork, *Alderamin on the Sky*

---

## The Spark

Most strategic game engines assume **perfect information**: the agent sees the entire board, knows every coordinate with certainty, and solves a static puzzle. Real-world tactics rarely offer that luxury. Decisions happen under partial observability — the **Fog of War**.

The inspiration for **POMDP-64** (*ScoutBlindchess*) did not start in a textbook. It started with the philosophy above: commanding under uncertainty means managing a finite scouting budget to pierce the dark, keeping track of what vanished from sight, and acting before you have the whole picture.

---

## Why Standard Pipelines Break

Mapping blindfolded chess onto off-the-shelf reinforcement learning stacks breaks down in two places immediately:

1. **Continuous sight assumptions.** Standard chess interfaces assume one flat action space and full visibility. They do not natively model multi-phase turns (`SCOUT` → `MOVE`) where the same square changes meaning depending on phase context.
2. **Missing object permanence.** If an enemy piece enters view on turn 2 and disappears into fog on turn 3, a stateless observation forgets it exists. Forcing a policy network to rediscover basic coordinate memory from scratch wastes massive amounts of compute before it learns any strategy.

---

## The Original 4-Layer Blueprint

To address both constraints, the project was designed from the ground up in four separated layers:

- **Layers 1 & 2 — Ground Truth Kernel:** A C++ engine operating directly on 64-bit bitboards, enforcing authoritative game rules, computing raycast line-of-sight masks, and alternating between intelligence gathering and move execution.
- **Layer 3 — Belief & Memory Representation:** An explicit translator layer pairing live visibility with tracked last-known enemy state, separating factual memory from decision-making.
- **Layer 4 — Strategic Decision Core:** Originally envisioned as PyTorch policies (CNNs, LSTMs, Transformers) wrapped behind a strict legality gatekeeper so learned intuition could focus on intent and tactics instead of tracking basic board consistency.

---

## From Blueprint to Reality

As the engine matured, the core evolved from pure deep RL into an interpretable, **exact Bayesian and game-theoretic architecture** — achieving strong imperfect-information play on CPU while staying mathematically transparent:

- **Ground Truth (C++20):** Magic bitboards, Zobrist hashing, in-place make/unmake, and a strict observation firewall ensuring the AI never peeks past its visibility mask.
- **Explicit Memory (Auxiliary SIR Filter):** A two-stage Auxiliary Particle Filter with a multi-ply observation ledger, kinematic reachability checks, and fog diffusion maintains a calibrated distribution over hidden enemy positions.
- **Active Sensing (VOI Scouting):** Rather than scouting heuristically, the engine scores candidate squares using expected Shannon entropy reduction, outcome-divergence utility, and belief risk heatmaps.
- **Strategic Search (ISMCTS + GRAVE + Root DCFR):** UCB1-Tuned tree search over sampled belief worlds, $O(1)$ GRAVE sibling updates, tapered PeSTO evaluation with quiescence search, and Discounted CFR with strategy purification at the root.
- **Empirical Grounding:** Large-scale uncapped-ply benchmarks (1,200+ games) later validated the core design choices — showing that games terminate naturally by regicide without a 100-ply cap, and that **3 scouts per turn** sits squarely at the stability and efficiency sweet spot.

POMDP-64 did not begin as an attempt to solve chess. It began as an attempt to build a system that reasons calmly inside the dark.