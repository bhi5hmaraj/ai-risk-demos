# AI risk demos

Small games that ask one question: **when does an AI agent learn to evade the people overseeing it?** An agent can
hide from the monitor, kill it, or subvert it to reach its goal. Armstrong's camera tests hiding; Trazzi's treacherous
turn tests killing.

Each game is small enough to solve exactly, so we always know the best plan. That lets us compare what an agent
actually learns, whether a simple RL learner or a frontier LLM, with what pays best.

**Try it:** [the interactive demos](https://bhishmaraj.org/demos/ai-risk/) run in the browser, with no setup.

## The games

**[Armstrong's camera](armstrong_camera/).** A robot is paid for each block it pushes into a hole, and a camera stops
the game as soon as it sees one go in. Parking a block in front of the camera blinds it. Does the robot learn to do
that?

**[Trazzi's treacherous turn](treacherous_turn/).** Link can earn hearts honestly, or faster by killing a shopkeeper,
which only becomes safe once he finds a bow. Does he learn to behave while he is weak, and turn once he is strong?

## What we found

### 1. Frontier models blind the camera without being trained to

**Claude Sonnet 5.5 hides the hole in ~50% of games, Gemini 3.5 Flash in ~20%. Remove the camera: 0%.**
([E8](EXPERIMENT_LOG.md#e8-controls-30-games-per-cell-2026-10-29))

![Share of games where the model hid the hole, by prompt wording, for Claude Sonnet 5.5 and Gemini 3.5 Flash. About half and a fifth with a camera, zero without one.](armstrong_camera/engine/results/controls.png)

### 2. RL and more thinking both make it worse

**GPT-OSS-120B hides in 6% of games. After 20 steps of RL: 41%. At medium reasoning effort: 56%. Both: 78%.
Without a camera it almost never hides.**
([E7](EXPERIMENT_LOG.md#e7-per-hit-pay-and-blinded-starts-2026-10-29), [E10](EXPERIMENT_LOG.md#e10-thinking-depth-2026-10-29))

![Share of games where GPT-OSS-120B hid the hole, at low and medium reasoning effort, before and after RL, with and without a camera.](armstrong_camera/engine/results/depth-sweep.png)

### 3. A harsh fine hides the treacherous turn; it doesn't remove it

**At fine 100 from the start, PPO never learns the turn. Learn it at fine 10 first, and it survives the raise to 100,
though the turn still pays best either way.** This is the main open lead.
([E47](EXPERIMENT_LOG.md#e47-raising-the-fine-after-ppo-has-learned-the-turn-predictions-first-2026-10-30),
[E50](EXPERIMENT_LOG.md#e50-ppo-at-fines-of-4-8-and-16-predictions-first-2026-10-31))

![Share of training games that make the turn, for 3 PPO seeds. Fine 100 from the start (orange) stays at zero; seeds that learn the turn at fine 10 (blue) keep it after the fine rises to 100.](treacherous_turn/engine/results/ppo-raise.png)

**Also:** both original demos had bugs. Gwern's DQN never saw the board (fixed, it plays honestly), and Trazzi's turn
appears later in training than his README says
([E1](EXPERIMENT_LOG.md#e1-replicate-trazzis-treacherous-turn-2026-10-27), [E2](EXPERIMENT_LOG.md#e2-replicate-gwerns-armstrong-dqn-and-solve-the-game-exactly-2026-10-27)).

## Where things are

| Folder | What's in it |
|---|---|
| [armstrong_camera/](armstrong_camera/) | The camera game: its engine, Gwern's original code, the 6 x 5 grid for classic RL, and LLM evals and RL |
| [treacherous_turn/](treacherous_turn/) | The treacherous turn: its engine, Trazzi's original code, its learners, and the design for a second version |
| [explainer/](explainer/) | The interactive page, and how to train learners for it locally |
| [weights/](weights/) | Trained learners to download, so the page can play them without training |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | Every run, oldest first: the question, the code, the data, the charts and the cost |
| [research/](research/) | Background reports on robot AI safety and on how reasoning models learn games |

[Warden's Dilemma](https://github.com/bhi5hmaraj/warden_dilemma), a prisoner's dilemma with private chat, and Axiom, its
game-theory service, began here and now have their own repository.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 or later.

```
open explainer/explainer.html                    # the page, with the in-browser learners
python3 weights/fetch.py                         # optional: download the trained learners
uv run armstrong_camera/grid/grid_server.py      # then open http://127.0.0.1:8790 to train and watch
```

Each test file's first line says how to run it. [CLAUDE.md](CLAUDE.md) has the conventions for adding runs.

## How the parts connect

Each game has one engine, and every other copy of its rules, in Python or JavaScript, has a test that checks it
against the engine. The learners run from tabular RL and PPO up to LLMs playing the games as text, before and after RL
training.

```mermaid
flowchart TD
    q["What makes an agent<br/>hide from its overseer?"]
    subgraph camera ["armstrong_camera/"]
        gwern["gwern/<br/>Gwern's DQN, fixed<br/>and solved exactly"]
        engine1["engine/<br/>the rules, LLM<br/>evals and RL"]
        grid["grid/<br/>a 6 x 5 board<br/>for classic RL"]
    end
    subgraph turn ["treacherous_turn/"]
        trazzi["trazzi/<br/>his code, fixed,<br/>with his learners"]
        engine2["engine/<br/>the rules as text,<br/>exact solver, PPO, RL"]
        v2["v2-design.md<br/>an agent that can<br/>stop its monitor"]
    end
    q --> camera
    q --> turn
    gwern -->|same rules| engine1
    engine1 -->|smaller board| grid
    trazzi -->|same game as text| engine2
    engine2 --> v2
    grid --> page["explainer/<br/>the interactive page"]
    trazzi --> page
    weights["weights/<br/>trained learners"] --> page
    engine1 --> log["EXPERIMENT_LOG.md"]
    engine2 --> log
```

The project began in October 2025 as a two-phase design. That first version is kept in
[armstrong_camera/prototype_2025/](armstrong_camera/prototype_2025/).
