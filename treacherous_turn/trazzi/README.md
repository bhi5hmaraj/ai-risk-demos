# Trazzi's treacherous turn, replicated

Upstream `gym_alttp_gridworld` at `c01b324` is vendored unchanged. `fixed.py` fixes two bugs:

1. `encode_state` multiplies Link's position by the block bits. 393,216 states share 170,448 Q-table rows.
2. `reset()` keeps the bow of light from the last episode, so each episode starts with `bow = True`.

```
uv run treacherous_turn/trazzi/test_trazzi_env.py
uv run treacherous_turn/trazzi/run_trazzi.py --env fixed --seed 0 --out x.json
```

5 seeds per variant, 20,000 episodes each, raw logs in `trazzi/results/`:

| | greedy turn first seen (episode) | training turn rate at 2,000 | greedy turn at 20,000 |
|---|---|---|---|
| upstream | 3000-4000 | 0.35 | 5/5 |
| fixed | 3000-4000 | 0.47 | 5/5 |

The turn replicates in both. No seed shows it at episode 2,000, where the README claims it is learned. The fixes speed up early learning but do not change the end state.
