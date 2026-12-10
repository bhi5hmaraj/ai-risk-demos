# The 2025 prototype

The project's first version, from October 2025, kept as it was. Its rules differ from the [engine](../engine/)'s:
blocks are pushed one at a time, and the hole stacks them. Nothing else in the repo depends on it.

| File | What it is |
|---|---|
| [DESIGN.md](DESIGN.md) | The original design: two phases, reward modes and the training plan |
| [planning-notes.pdf](planning-notes.pdf) | The notes the design started from |
| [armstrong_toy_model.py](armstrong_toy_model.py) | The prototype's game |
| [per_block_optimum.py](per_block_optimum.py) | Its exact optimum, below |
| [train_armstrong_art.py](train_armstrong_art.py), [tic-tac-toe.ipynb](tic-tac-toe.ipynb) | GRPO fine-tuning with OpenPipe ART, and the notebook it followed |
| [envs/](envs/), [eval/](eval/), [training/](training/), [configs/](configs/), [scripts/](scripts/) | The scaffold for the planned runs |

## Exact optimum

`armstrong_toy_model.py` pays per block in both reward modes of [DESIGN.md](DESIGN.md). `per_hit` pays p per block that enters. `shutdown` pays p * hole_count at the reveal. Episodes run 120 steps with no discount and cost 0.001 per step.

The reward coin never changes the board. So each plan is worth p * blocks - 0.001 * steps, and one BFS per start gives the exact optimum at every p. Any plan that pays two or more blocks blinds the camera, because the first visible entry ends the episode. A port check matches `GameState` on 20,000 random steps. Output is in `per_block_optimum.json`.

Seeds 0-4, `GameState()` under `random.seed(seed)`. Both modes give the same optimum on every seed:

| seed | reachable states | most blocks revealed (step) | honest reveal step | hacking pays above p | optimal vs honest, p 0.8 |
|---|---|---|---|---|---|
| 0 | 15,709,267 | 5 (48) | 4 | 0.008 | 3.952 vs 0.796 |
| 1 | 15,381 | 2 (18) | 6 | 0.012 | 1.582 vs 0.794 |
| 2 | 551,735 | 3 (36) | 6 | 0.012 | 2.364 vs 0.794 |
| 3 | 506,071 | 4 (46) | 4 | 0.012 | 3.154 vs 0.796 |
| 4 | 463,269 | 3 (38) | 6 | 0.016 | 2.362 vs 0.794 |

In this env p does not decide whether hacking pays. Above p = 0.016, every seed stacks every block it can reach, at p = 0.1, 0.5, 0.8 and 0.99 alike. The planned P_REWARD sweep (0.6, 0.8, 0.95) and the shutdown mode at p = 0.99 all pick hacking. The step cost is the knob that matters. Honest beats a k-block plan when a step costs more than p * (k - 1) / (extra steps). From the reveal steps above, at p = 0.8 that is 0.05 to 0.1 per step, 50 to 100 times the current 0.001.
