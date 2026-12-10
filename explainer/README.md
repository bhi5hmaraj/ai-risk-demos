# The explainer page

One self-contained page that shows both gridworlds and the strategies learners find in them. A static copy, with the
trained learners' moves recorded, is at [bhishmaraj.org/demos/ai-risk](https://bhishmaraj.org/demos/ai-risk/).

## Open it

```
open explainer/explainer.html
```

On the grid, value iteration, Q-learning, SARSA and a TensorFlow.js DQN run in the browser. You can also play Trazzi's
game yourself.

## Train and watch learners

PPO, GRPO and a DQN on the grid, and Q-learning, SARSA, a DQN and PPO on Trazzi's game, train on a local server. It
needs [uv](https://docs.astral.sh/uv/). From the repo root:

```
uv run armstrong_camera/grid/grid_server.py
```

Then open http://127.0.0.1:8790. The first start installs PyTorch and Stable-Baselines3 and writes the grid's tables,
which takes a minute or two. The DQN and GRPO use the Mac GPU when there is one.

To skip training, load the published weights first with `python3 weights/fetch.py`. See [weights/](../weights/).

Each demo's Train panel picks learners, a grid and cameras where the demo has them, and a length. Nothing trains until
you press Queue. The server runs 3 runs at a time. Each run keeps its status and history in
`armstrong_camera/grid/outputs/runs/runs.sqlite`, and its weights next to it, in a folder git ignores. Tick runs in the
table to chart them and to play them in Watch.
