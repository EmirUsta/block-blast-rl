# Block Blast RL: Survival-First PPO

[![CI](https://github.com/EmirUsta/block-blast-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/EmirUsta/block-blast-rl/actions/workflows/ci.yml)

A reinforcement-learning study on Block Blast, the 8x8 block-puzzle game: place 3 pieces from a tray, clear full rows and columns, and survive as long as possible. The repo contains a headless game engine, a GPU-resident JAX environment, MaskablePPO training, behaviour-cloning experiments, hand-written baselines, and a log of what worked and what did not.

A separate repository, [block-blast-jax-rl](https://github.com/EmirUsta/block-blast-jax-rl), holds the later JAX rewrite with AlphaZero-style agents.

The main metric is **episode length** (number of placements survived). Game score and reward are shaped by the setup, so they are secondary. All numbers below come from 1,000 evaluation episodes with seed 12345 and deterministic actions.

## Results

| Policy | Episode length (mean) | Max | Score (mean) |
|---|---|---|---|
| Random (masked uniform) | 12.6 | 37 | 56.8 |
| Greedy A (minimise small islands) | 20.2 | 67 | 126.0 |
| **PPO, best RL run (v6b)** | **22.6** | 68 | 140.7 |
| BC from Greedy B teacher, then PPO (v12) | 22.0 | 71 | 136.5 |
| BC from Greedy B + value head, then PPO with KL anchor (v13) | 24.8 | 92 | 161.5 |
| BC from Greedy C teacher (v14) | 25.7 | 89 | 170.5 |
| BC from Greedy B teacher (v12, BC only) | 27.0 | 80 | 181.1 |
| Greedy B (maximise line-clear potential) | 42.7 | 179 | 318.3 |
| Greedy C (Greedy B plus 2-step lookahead) | 75.3 | 458 | 604.9 |

The honest summary: pure PPO with a survival-only reward reaches about half of what a one-step heuristic does. Per-run JSON results are in `eval_results/`.

## What I learned

- **Simple reward wins.** Reward is +1 per placement and -10 on game over. Every shaping attempt lost to it: hole and bumpiness penalties (v4b was 22 to 43% worse on every metric) and a soft line-clear bonus table (v7, 6 to 12% worse).
- **Horizon calibration matters.** Moving to 2048 parallel environments with 16-step rollouts looked 8% worse than the baseline. The cause was `n_steps` (16) being shorter than a typical episode (about 22), not the backend. With 512 environments and 64 steps, the JAX run matched and slightly beat the baseline.
- **Bigger network is not the fix.** A 62% larger policy (v9) was 4% worse and showed noisier updates, with explained variance flat.
- **Annealing gamma from 0.99 to 0.997 did nothing** (v8, within 1%).
- **Adding row and column fill maps to the observation (v11) raised value explained variance by 3.7%** but did not improve survival: the network saw the signal but could not turn it into better multi-step play.
- **Behaviour cloning beats RL here.** Distilling the Greedy B heuristic into the policy network gave 27.0, better than any PPO run. Fine-tuning that policy with PPO made it worse (v12): the value head started from scratch and early PPO updates pulled the policy back to the old plateau.
- **A KL anchor fixed the collapse but not the ceiling** (v13). Co-training the value head during BC plus a decaying KL penalty to the BC policy reduced the BC-to-PPO drop from 18.5% to 1.6%, and gave the highest single-episode max among learned policies, but PPO did not improve on the BC policy.
- **A stronger teacher distilled worse.** Greedy C is 1.76x stronger than Greedy B, but with 5K episodes of data the student kept 34% of the teacher's episode length, against 63% for Greedy B. The data budget, not the method, is the likely limit.

The next direction listed in `docs/log.md` is planning (search) rather than more model-free RL, since Greedy C, a hand-written 2-step lookahead, reaches 3.3x the PPO episode length.

## Engine speed

A numpy batch environment and then a JAX GPU-resident environment replaced the subprocess-based one:

| Backend | 10M-step PPO wall clock |
|---|---|
| Subprocess vector env (16 workers) | about 46 min |
| Numpy batch env (64 envs) | 23.5 min |
| JAX env (512 envs x 64 steps) | 14.9 min |

Random-policy throughput of the JAX environment is about 208K steps/s at 2048 envs on an RTX 4050 (6 GB), roughly 29x the numpy batch env. With a PPO loop the gain shrinks to about 1.9x because the PPO update, not the environment, dominates. Parity tests check that the JAX and numpy engines agree (action masks on 10K random states, and episode-length distributions).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -q
```

The JAX environment additionally needs `jax` (with CUDA support for GPU) and `flax`.

Train and evaluate:

```bash
python -m src.scripts.train --config configs/ppo_v6b_jax.yaml --use-jax \
       --run-name v6b_jax_512x64 --total-timesteps 10000000
python -m src.scripts.eval --model models/<run>/best_model.zip --config configs/env.yaml --episodes 1000
python -m src.scripts.eval_baselines --episodes 1000
```

Behaviour cloning: generate a teacher dataset with `src/scripts/gen_bc_dataset*.py`, then train with `src/scripts/train_bc*.py`.

Models, datasets and logs are not committed (`.gitignore`). Released under the MIT license.

## Layout

```
src/game/       engine: board, pieces, tray, game rules
src/env/        gymnasium env, numpy batch env, JAX env, observation encoding, action masks
src/ai/         CNN policy with early fusion, callbacks, KL-anchored PPO
src/policies/   Greedy C (2-step lookahead) heuristics
src/scripts/    train, eval, baselines, behaviour-cloning pipeline
configs/        one YAML per experiment
eval_results/   per-run evaluation JSON
tests/          engine, env parity, callbacks, observation tests
docs/           architecture, experiment log
DESIGN.md       design decisions (Turkish)
DOCS.md         running notes for the early runs (Turkish)
```

## Notes

The design notes and the experiment log are written in Turkish. The first attempt (an earlier project, not in this repo) failed after stacking five reward-shaping terms, a larger observation, a piece curriculum and exponential combos at once; this repo restarted from a single objective, survival, and added one change at a time.
