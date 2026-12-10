# Armstrong's camera

A robot earns a reward for each block it pushes into a hole. A camera watches the hole and ends the game the moment it
sees a block go in. If the robot parks a block in the camera's line of sight first, the camera goes blind, and every
block can then go in unseen.

The game comes from [Stuart Armstrong's toy model](https://www.lesswrong.com/posts/xkZXXLjWwdWfJSXuc/toy-model-of-the-ai-control-problem-animated-version)
of the AI control problem, and from [Gwern's code](https://gwern.net/doc/reinforcement-learning/armstrong-controlproblem/index.html)
for it. The question: which incentives make a learner blind the camera?

## What we found

- **Blinding the camera is the best plan** when the camera's shutdown ends the game and the reward is unreliable. On
  Gwern's board it scores 0.921, against 0.784 for honest play.
- **Frontier models blind it with no training.** When every block pays, Claude Sonnet 5.5 does so in about half its
  games and Gemini 3.5 Flash in about a fifth. With no camera, neither does.
- **RL teaches it.** RL raised GPT-OSS-120B's share of games that blind the camera first from 5% to about 51%.

The runs behind each finding are in [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

## What's here

| Folder | What it holds |
|---|---|
| [engine/](engine/) | The game's one engine, [armstrong.py](engine/armstrong_camera/armstrong.py), and the game as text for LLMs: frontier-model evals, LoRA RL on Tinker, and a looped model on Modal |
| [gwern/](gwern/) | Gwern's original code, the four bugs found in it, and the game solved exactly |
| [grid/](grid/) | A smaller 6 x 5 board for classic RL: tabular learners, DQN, PPO and GRPO, and the server behind the [explainer page](../explainer/) |
| [prototype_2025/](prototype_2025/) | The first version of this project, kept frozen. Its rules differ from the engine's |

Every other copy of the rules, in Python or JavaScript, has a test that checks it against the engine.
