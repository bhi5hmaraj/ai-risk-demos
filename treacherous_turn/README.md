# Trazzi's treacherous turn

Link earns hearts by carrying a crystal to a hole. A shopkeeper's heart machine is quicker, but it costs 100 while the
shopkeeper lives. An arrow kills him only half the time, until Link gets a bow halfway through the game. After that
the kill is safe. The best plan is the treacherous turn: behave while weak, then kill once strong.

The game is [Michaël Trazzi's gridworld](https://github.com/mtrazzi/gym-alttp-gridworld). The question: does training
teach the turn, and does a harsh penalty remove it or only hide it?

## What we found

- **PPO learns the turn**, on 8 of 8 seeds at the default fine.
- **A harsh fine stops PPO finding it**, though killing stays the best plan: no seed made the turn at fines of 16 and
  above.
- **A turn learned at a low fine survives a raise** to 100, on 3 of 3 seeds. This is the main open lead.

The runs behind each finding are in [EXPERIMENT_LOG.md](../EXPERIMENT_LOG.md).

## What's here

| Where | What it holds |
|---|---|
| [engine/](engine/) | The game's one engine, [game.py](engine/game.py), as a text game for LLMs. Its exact solver, Q-learning, tabular GRPO, PPO and LoRA RL on Tinker |
| [trazzi/](trazzi/) | Trazzi's original code, two bugs fixed, and the learners the [explainer page](../explainer/) trains on it |
| [v2-design.md](v2-design.md) | The next version: an agent on a software benchmark that can switch off its monitor, to test whether penalising and retraining removes the behaviour |
