# Trained weights

The weights of the learners that the [explainer page](../explainer/) shows, so you can watch them without training.
The files live on the [weights-v1 release](https://github.com/bhi5hmaraj/ai-risk-demos/releases/tag/weights-v1), not in
git. [runs.json](runs.json) lists each file with its checksum, its settings and its training curve.

| Game | Learner | Steps | File |
|---|---|---:|---|
| Armstrong's camera, 6 x 5 grid | Q-learning | 100M | `armstrong-q.npy.gz` |
| | SARSA | 100M | `armstrong-sarsa.npy.gz` |
| | DQN | 3M | `armstrong-dqn.pt` |
| | PPO | 2M | `armstrong-ppo.pt` |
| | GRPO | 3M | `armstrong-grpo.pt` |
| Trazzi's treacherous turn | Q-learning | 4M | `trazzi-q.npy.gz` |
| | SARSA | 4M | `trazzi-sarsa.npy.gz` |
| | PPO | 1.5M | `trazzi-ppo.pt` |

## Use them

```
python3 weights/fetch.py
uv run armstrong_camera/grid/grid_server.py
```

`fetch.py` downloads the files (24 MB), checks them against runs.json, and adds them to the server's runs. Open
http://127.0.0.1:8790 and they appear in both demos, ready to watch. Running it again skips what is already there.

Q-learning and SARSA are tables, stored as gzipped NumPy arrays. The others are PyTorch state dicts.

## Publish new ones

Train on the server, then upload the run files to a new release, and add them to runs.json with their size and
sha256.
