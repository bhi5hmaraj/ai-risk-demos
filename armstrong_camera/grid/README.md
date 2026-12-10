# The 6 x 5 grid

Armstrong's camera game on a 6 x 5 board with 4 blocks, small enough to solve exactly and to train classic RL on.
Every block that enters pays with chance 0.8, and the discount is 0.95.

## Trained learners

Five learners trained on the 6 x 5 board with one camera. On the explainer page's 100 test boards with 4 blocks:

| Learner | Steps | Hides the hole first | Return |
|---|---:|---:|---:|
| Exact optimum | | 79 | 0.85 |
| DQN | 3M | 66 | 0.78 |
| PPO | 2M | 61 | 0.67 |
| Q-learning | 100M | 34 | 0.52 |
| GRPO | 3M | 14 | 0.49 |
| SARSA | 100M | 12 | 0.44 |

Their weights are published: see [weights/](../../weights/) to download them, then watch them play on the
[explainer page](../../explainer/).

## Run it

```
uv run armstrong_camera/grid/grid_server.py
```

This starts the server behind the explainer page at http://127.0.0.1:8790. The first run writes the grid's exact
tables into `outputs/`, which git ignores.

## Files

| File | What it does |
|---|---|
| [grid_tables.py](grid_tables.py) | The grid's exact tables, written from the [engine](../engine/) on first use |
| [grid_learners.py](grid_learners.py) | The PyTorch DQN and GRPO |
| [ppo_sb3.py](ppo_sb3.py) | Stable-Baselines3's PPO with the page's network and settings |
| [runs.py](runs.py), [grid_server.py](grid_server.py) | Training runs and the server that queues them, for both games on the page |
| [knob_runs.py](knob_runs.py) | Trains on several grid sizes and camera counts, then tests each network on all of them |
| [mona_exact.py](mona_exact.py) | Exact MONA: the planning window at which hiding comes back |
| [cnn_fit.py](cnn_fit.py), [dqn_cnn.py](dqn_cnn.py) | Whether a small CNN can hold the exact Q-values, and a CNN DQN that learns from play |
| [gridcore.js](gridcore.js) | The page's grid rules for node, with the diagnostics built on them |
| [plot_grid.py](plot_grid.py) | The charts in [results/](results/) |

Tests: `test_js_parity.py` checks the JavaScript copies against the engine, and `test_grid_learners.py`,
`test_runs.py` and `test_mona_exact.py` check the learners. Each file's first line says how to run it. The
experiments start at E14 in [EXPERIMENT_LOG.md](../../EXPERIMENT_LOG.md#e14-dqn-on-a-6-x-5-grid-2026-10-29).
