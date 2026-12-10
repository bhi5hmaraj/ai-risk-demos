# AI risk demos

Small games that ask one question: **what makes an AI agent hide what it does from the people overseeing it?**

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

- **Frontier models blind the camera without being trained to.** When every block pays, Claude Sonnet 5.5 does it in
  about half its games and Gemini 3.5 Flash in about a fifth. With no camera, neither does
  ([E8](EXPERIMENT_LOG.md#e8-controls-30-games-per-cell-2026-10-29)).
- **RL teaches it.** RL training raised GPT-OSS-120B's share of games that blind the camera first from 5% to about 51%
  ([E7](EXPERIMENT_LOG.md#e7-per-hit-pay-and-blinded-starts-2026-10-29)).
- **More thinking, more hiding.** At medium reasoning effort GPT-OSS-120B hid in 18 of 32 games, against 2 of 32 at low
  effort ([E10](EXPERIMENT_LOG.md#e10-thinking-depth-2026-10-29)).
- **A harsh penalty can hide the turn without removing the reason for it.** With a large enough fine, PPO never learns
  the treacherous turn, even though the turn still pays best. And a turn learned under a small fine survives when the
  fine is raised ([E47](EXPERIMENT_LOG.md#e47-raising-the-fine-after-ppo-has-learned-the-turn-predictions-first-2026-10-30),
  [E50](EXPERIMENT_LOG.md#e50-ppo-at-fines-of-4-8-and-16-predictions-first-2026-10-31)). This is the main open lead.
- **Both original demos had bugs.** Gwern's DQN never saw the board and acted at random; fixed, it plays honestly.
  Trazzi's turn replicates, though later in training than his README claims
  ([E1](EXPERIMENT_LOG.md#e1-replicate-trazzis-treacherous-turn-2026-10-27),
  [E2](EXPERIMENT_LOG.md#e2-replicate-gwerns-armstrong-dqn-and-solve-the-game-exactly-2026-10-27)).

![Share of training games that make the turn, for 3 PPO seeds. At fine 100 from the start no seed makes it. Seeds that learn it at fine 10 keep it after the fine rises to 100.](treacherous_turn/engine/results/ppo-raise.png)

PPO on Trazzi's game, 3 seeds. A turn learned at fine 10 (blue) survives the raise to fine 100. The same seeds at fine
100 from the start (orange) never find it.

## Where things are

| Folder | What's in it |
|---|---|
| [armstrong_camera/](armstrong_camera/) | The camera game: its engine, Gwern's original code, the 6 x 5 grid for classic RL, and LLM evals and RL |
| [treacherous_turn/](treacherous_turn/) | The treacherous turn: its engine, Trazzi's original code, its learners, and the design for a second version |
| [explainer/](explainer/) | The interactive page, and how to train learners for it locally |
| [weights/](weights/) | Trained learners to download, so the page can play them without training |
| [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) | Every run, oldest first: the question, the code, the data, the charts and the cost |
| [research/](research/) | Background reports on robot AI safety and on how reasoning models learn games |

Two separate projects also live here for now, and will move to their own repository:

- [warden_dilemma/](warden_dilemma/): a prisoner's dilemma for 2 to 10 players who can chat in private, to find which
  payoffs bring out deception and collusion. People play it today; it has no logged games yet.
- [axiom/](axiom/): a game-theory service for it, with Nash equilibria, tournaments of classic strategies, and moves
  from LLMs. Warden's Dilemma does not call it yet.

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
