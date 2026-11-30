# polytopia_rl

A deterministic, headless Rust simulator of a reduced 1v1 Battle of Polytopia (v1 and v2 rulesets),
with Python bindings and a PPO agent trained against scripted bots and through self-play.

## Status

- **Game v1:** a reduced ruleset with 9 technologies and 4 trainable units. A PPO agent trained on a bot
  curriculum and then self-play beats the scripted bots 97–100% of the time.
- **Game v2** (`ruleset = v2`): v1 plus 7 land technologies, 3 units (`Swordsman`, `Catapult`,
  `Knight`) with `Stiff`/`Persist`, roads and city connections, economy buildings, `BurnForest`,
  `Disband`, `Destroy`, monuments, corner lighthouses, and a 6-channel damage-preview observation.
  v2 leaves every v1 rule, replay, and hash unchanged.
- **v2 training results** (`docs/RL_REPORT.md`, M22–M23): distilling the v1 policy into the
  `arch="v2"` network gives the most consistent bot-curriculum result (rush_e0 0.986 against 0.971–0.974
  for the other arms; not significant at 3 seeds). Revised self-play from that checkpoint gains
  +90 Elo over the legacy snapshot pool (p 0.04) and runs 57% faster. Every arm wins 97–100% of
  greedy games against each bot, so the bot suite no longer separates v2 policies; head-to-head Elo
  does.
- Test counts, hashes, and next steps: [`docs/STATUS.md`](docs/STATUS.md).

## Layout

| Path | What |
| --- | --- |
| `crates/sim-core` | Pure, deterministic game rules: state, `legal_actions`, `apply`, map gen, combat, movement, `PlayerView`. |
| `crates/bots` | Scripted opponents (`random`, `rush`, `economy`) supporting v1 and v2, plus match runner. |
| `crates/sim-tools` | State digests, replay logs, text renderer, HTML viewer, and the `polytopia` CLI. |
| `crates/sim-env` | RL environment: v1/v2 observations, factored action space and masks, rewards, spec hashes. |
| `crates/sim-py` | PyO3 bindings (`polytopia_sim`). |
| `data/`, `data/v2/` | JSON rules tables (units, techs, site actions, rewards, buildings, monuments, rules). |
| `python/polytopia_rl` | Policy networks (`arch="v1"`/`"v2"`), PPO, curriculum, transfer, self-play/PFSP, suite, Elo, tournaments, experiment harness. |
| `python/configs`, `python/experiments` | Training configs (`v1` & `v2`) and multi-seed experiment specs (`transfer22.json`, `selfplay23.json`, etc.). |
| `scripts/` | Check gate (`check.sh`) and training/evaluation launchers. |
| `docs/` | Authoritative rulebook (`SPEC.md`), status, decisions, workflow, milestone briefs, and RL report. |

## Setup

Requirements: Rust (stable) and [pixi](https://pixi.sh), which provides Python 3.12, PyTorch
(`linux-64` CUDA 12.9 and `osx-arm64` CPU), `maturin`, and `pytest`.

```sh
pixi install
pixi run check        # test-lock check, fmt, clippy -D warnings, Rust tests, Python & RL tests
```

`pixi run check` (`scripts/check.sh`) is the single quality gate. Inside a git worktree,
`scripts/py_check.sh` and `scripts/rl_check.sh` automatically build an isolated wheel into
`target/pyext` instead of touching the main checkout's Python environment.

## Usage

### Simulator CLI

Pass `--ruleset v2` to `play`, `play-random`, or `tournament` to use the v2 ruleset (defaults to `v1`):

```sh
cargo run --release -p sim-tools --bin polytopia -- play --bots rush,economy --seed 1 --out game.json
cargo run --release -p sim-tools --bin polytopia -- play --bots rush,economy --seed 1 --ruleset v2 --out game_v2.json
cargo run --release -p sim-tools --bin polytopia -- verify game.json
cargo run --release -p sim-tools --bin polytopia -- view game.json --step 10
cargo run --release -p sim-tools --bin polytopia -- html game.json game.html
cargo run --release -p sim-tools --bin polytopia -- tournament --bots random,rush,economy --games 100 --ruleset v2
```

`scripts/demo.sh` builds, verifies, and renders a sample replay.

### Training, Evaluation, and Experiments

Run inside the pixi environment (outputs go to `runs/`).

The v2 training path is a bot curriculum with v1→v2 distillation, then revised self-play:

```sh
# 1. v2 bot curriculum, distilling from a trained v1 checkpoint
pixi run scripts/train.sh python/configs/v2_curriculum.json \
  teacher_checkpoint=runs/<v1_run>/latest.pt distill_coef=0.1 distill_steps=3000000

# 2. Revised self-play (PFSP, live two-sided self-play, stream rollouts) from step 1
pixi run scripts/selfplay.sh python/configs/v2_selfplay_revised.json --init-checkpoint runs/<run>/ckpt_final.pt
```

v1 training, the legacy snapshot-pool self-play (`selfplay.json`, `v2_selfplay.json`), and prefix
warm-start (`warm_start_checkpoint=...`) remain available:

```sh
pixi run scripts/train.sh python/configs/curriculum.json
pixi run scripts/selfplay.sh python/configs/selfplay.json

# Evaluation suite and pool tournament
pixi run scripts/suite.sh runs/<run>/latest.pt
pixi run scripts/tournament.sh runs/<run>

# Multi-seed experiments (arms x seeds)
pixi run scripts/experiment.sh run python/experiments/transfer22.json
pixi run scripts/experiment.sh report python/experiments/transfer22.json
```

Any config field can be overridden on the command line as `key=value` (e.g., `arch=v2`,
`shaping_weight=0.0`).

## Documentation

- [`docs/SPEC.md`](docs/SPEC.md): single authoritative rulebook for game v1 and v2.
- [`docs/STATUS.md`](docs/STATUS.md): current state, hashes, test counts, and next actions.
- [`docs/RL_REPORT.md`](docs/RL_REPORT.md): training runs and multi-seed experiment results (M10–M23).
- [`docs/DECISIONS.md`](docs/DECISIONS.md), [`docs/QUESTIONS.md`](docs/QUESTIONS.md): answered decisions (Q1–Q59) and open agent questions.
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md), [`docs/ORCHESTRATOR.md`](docs/ORCHESTRATOR.md), [`CLAUDE.md`](CLAUDE.md): agent workflow and coding rules.
- `docs/MILESTONE_N.md`: per-milestone briefs (M1–M23).

## Determinism

The same seed and the same actions produce the same game byte for byte: all randomness comes from
a `pcg32` RNG stored inside the game state, iteration order never depends on hashing, and every
replay file carries a per-step state digest verified by `polytopia verify`.
