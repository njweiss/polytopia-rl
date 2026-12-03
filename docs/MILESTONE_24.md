# Milestone 24: Turn-Boundary GAE, Specialist Action Masking & Mini-League Exploiter Setup

Pure-Python RL milestone addressing the two root causes identified by the M22/M23 telemetry
(`docs/RL_REPORT.md`):

1. **Turn-boundary credit assignment (`discount_mode="turn"`):** in `gae.py` and `ppo.py`, discount
   `gamma` and `gae_lambda` only on `EndTurn` transitions rather than on every intra-turn agent action.
   Within a turn all actions telescope without decay (`gamma_step = 1`, `lam_step = 1`), giving
   multi-turn investments (saving 5–8 stars for Swordsmen/Catapults/Knights, researching `Roads` or
   `FreeSpirit -> Chivalry`) ~9× stronger gradient signal than per-action discounting (`0.949^45 ≈ 0.095`
   vs `0.94^3 ≈ 0.83` across 3 turns).
2. **Training- and eval-time specialist action masking (`masking.py` + `mask_train_units`, `mask_rewards`):**
   - Clean, reusable `ActionFilter` (also unifying `telemetry.py`'s `v1_only_batch_policy`) that masks
     specified unit types from `Train` (e.g. `["warrior"]`) and/or specified rewards from `ChooseReward`
     (e.g. `["park"]`), propagating empty kind/actor masks cleanly across all three factored stages so
     `categorical.sample` never sees an all-False row.
   - Stored in `PPOConfig` so specialist checkpoints automatically obey their own `ActionFilter` across
     `train.py` (rollouts, self-play snapshots, eval, ratings, tournament, and pinned `anchor_checkpoints`),
     `evaluate.py`, `suite.py`, `tournament.py`, `experiment.py`, and `telemetry.py`.
   - Unmasking is automatic when fine-tuning via `--init-checkpoint` under a new config with empty
     `mask_train_units` / `mask_rewards`, while pinned anchors always obey their own checkpoint's filter
     (and never get stacked into `StackedSnapshots` if their filter differs from the learner's).
3. **Unshaped turn-GAE config & 2-stage mini-league experiment specs:**
   - `python/configs/v2_selfplay_turn_unshaped.json` (`shaping_weight=0.0` from step 0,
     `discount_mode="turn"`, `gamma=0.99`, `gae_lambda=0.95`, built on M23's revised self-play).
   - `python/experiments/exploiter24.json` (Stage 1: 3 arms comparing `turn_unshaped`, `no_warrior`
     with `mask_train_units=["warrior"]` + `mask_rewards=["park"]`, and `no_warrior_ent02` with
     `ent_coef=0.02`, all with frozen `selfplay23/revised/seed1/ckpt_final.pt` as both pinned anchor
     and `reference` for `elo_vs_ref`).
   - `python/experiments/league24.json` (Stage 2: unmasked revised self-play pinning both
     `selfplay23/revised/seed1/ckpt_final.pt` and `exploiter24/no_warrior/seed1/ckpt_final.pt` as
     `anchor_checkpoints`, plus a direct unmasked fine-tune arm from `no_warrior`).

**The hard constraint:** zero changes to `crates/`, `data/`, `obs_hash`, `rules_hash`, legacy configs
(`selfplay.json`, `v2_selfplay.json`, `v2_selfplay_revised.json`), or pre-existing tests. When
`discount_mode="action"`, `mask_train_units=[]`, and `mask_rewards=[]` (defaults), every existing
M10–M23 training and evaluation path is bit-for-bit identical.

## In scope

1. `python/polytopia_rl/masking.py` (new module):
   - `ActionFilter`: 3-stage factored action mask filter (`mask_kinds`, `mask_args`, `is_noop`,
     `from_config(cfg, spec) -> ActionFilter | None`, `v1_only(v1_spec, v2_spec) -> ActionFilter`,
     `wrap_masks_fn(envs, num_tiles) -> Callable`, `filter_single(env) -> Callable`,
     `wrap_vec_env(vec_env) -> Callable`).
   - `REWARD_PAIRS`: the four 2-option level reward menus (`("workshop", "explorer")`,
     `("city_wall", "resources")`, `("population_growth", "border_growth")`, `("park", "super_unit")`).
2. `python/polytopia_rl/gae.py`:
   - Add optional `turn_end: Tensor | None = None` to both `compute_gae(...)` and
     `compute_gae_segments(...)`.
3. `python/polytopia_rl/config.py`:
   - Add `discount_mode: str = "action"`, `mask_train_units: list[str] = field(default_factory=list)`,
     `mask_rewards: list[str] = field(default_factory=list)`.
   - Validate all three in `PPOConfig.from_json` (and update its docstring).
4. `python/polytopia_rl/ppo.py`:
   - Store `end_turn_kind: int | None` on `RolloutBuffer` (from `spec["action_types"].index("end_turn")`
     when present).
   - Accept optional `action_filter: ActionFilter | None = None` in `collect_rollout`,
     `collect_rollout_interleaved`, and `collect_rollout_stream`.
   - In `train_update`: when `getattr(cfg, "discount_mode", "action") == "turn"`, pass
     `turn_end=(buffer.kinds == buffer.end_turn_kind)` (or flattened for `compute_gae_segments`) to GAE.
5. `python/polytopia_rl/selfplay.py`, `stacked.py`, `evaluate.py`, `suite.py`, `tournament.py`,
   `experiment.py`, `telemetry.py`, `train.py`:
   - Accept optional `action_filter=None` in `net_batch_policy`, `net_policy`, `stacked_batch_policy`,
     and `collect_telemetry`.
   - Store optional `action_filter` on `Entry` (default `None`); pinned anchors with a non-None
     `action_filter` (or `net_template`) dispatch through `self._policy(entry)` rather than
     `StackedSnapshots`, so an unmasked learner can play against a masked pinned anchor (and vice versa).
   - Wire `ActionFilter.from_config(cfg, spec)` in `train.py` (rollouts, learner's own snapshots,
     in-training suite/eval/ratings, `finish_selfplay`, and pinned anchors using each anchor's own
     `anchor_ck.cfg`!) and in `suite.main`, `tournament.main`, `experiment._Evaluator`, and
     `telemetry.main`.
   - Simplify `telemetry.v1_only_batch_policy` to delegate to `ActionFilter.v1_only(v1_spec, v2_spec)`.
6. Shipped configs & experiment specs:
   - `python/configs/v2_selfplay_turn_unshaped.json`
   - `python/experiments/exploiter24.json`
   - `python/experiments/league24.json`

## Out of scope

Running GPU training runs (owner runs on `wsl`); modifying Rust (`crates/`), `data/`, `obs_hash`,
`rules_hash`, legacy configs, or pre-existing tests; map-size resizing or `rel_bias` cropping;
multi-process PBT orchestration.

## Public API (fixed so tests can import it)

```python
# python/polytopia_rl/masking.py
REWARD_PAIRS: tuple[tuple[str, str], ...] = (
    ("workshop", "explorer"),
    ("city_wall", "resources"),
    ("population_growth", "border_growth"),
    ("park", "super_unit"),
)

class ActionFilter:
    def __init__(
        self,
        spec: dict,
        *,
        mask_kinds: Collection[int] = (),
        mask_args: dict[int, Collection[int]] | None = None,
    ): ...

    @property
    def is_noop(self) -> bool: ...

    @classmethod
    def from_config(cls, cfg, spec: dict) -> ActionFilter | None: ...

    @classmethod
    def v1_only(cls, v1_spec: dict, v2_spec: dict) -> ActionFilter: ...

    def wrap_masks_fn(self, envs: list, num_tiles: int) -> Callable: ...

    def filter_single(self, env) -> Callable: ...

    def wrap_vec_env(self, vec_env) -> Callable: ...
```

```python
# python/polytopia_rl/gae.py
def compute_gae(
    rewards: Tensor,
    values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    next_values: Tensor,
    last_value: Tensor,
    gamma: float,
    lam: float,
    turn_end: Tensor | None = None,
) -> tuple[Tensor, Tensor]: ...

def compute_gae_segments(
    rewards: Tensor,
    values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    next_values: Tensor,
    segment_end: Tensor,
    gamma: float,
    lam: float,
    turn_end: Tensor | None = None,
) -> tuple[Tensor, Tensor]: ...
```

## Rules

### 1. Turn-Boundary GAE (`gae.py` & `ppo.py`)

- When `turn_end is None` (default): exact M10/M23 behavior (`g = gamma`, `gl = gamma * lam` every step).
- When `turn_end is not None`:
  - `turn_end` must have the exact same shape as `rewards` (`ValueError` on mismatch).
  - For each step (boolean `te = turn_end[t]`):
    - `step_g = gamma` if `te` else `1.0`
    - `step_gl = gamma * lam` if `te` else `1.0`
    - `delta = rewards[t] + step_g * v_next * not_term - values[t]`
    - `a_next = delta + step_gl * not_done * a_next`
  - Returns `(advantages, advantages + values)` with the exact same dtype and device as `rewards`.
- In `train_update`:
  - When `getattr(cfg, "discount_mode", "action") == "turn"`:
    - Requires `buffer.end_turn_kind is not None` (`ValueError` otherwise).
    - Builds `turn_end = (buffer.kinds == buffer.end_turn_kind)` (or `flat["kinds"] == buffer.end_turn_kind`
      when `buffer.segment_end is not None`) and passes it to `compute_gae` / `compute_gae_segments`.
  - When `discount_mode == "action"`: passes `turn_end=None` (exact M10–M23 behavior).

### 2. `PPOConfig` Fields & Validation (`config.py`)

New fields and defaults:
- `discount_mode: str = "action"`
- `mask_train_units: list[str] = field(default_factory=list)`
- `mask_rewards: list[str] = field(default_factory=list)`

Validation in `PPOConfig.from_json`:
- `discount_mode in ("action", "turn")` (else `ValueError`).
- `mask_train_units`: must be a `list` of unique `str`, each a valid trainable unit for `cfg.ruleset`:
  - For `ruleset == "v1"`: `{"warrior", "rider", "archer", "defender"}` (`super_unit` is not trainable
    and v2 units are invalid under `v1`).
  - For `ruleset == "v2"`: `{"warrior", "rider", "archer", "defender", "swordsman", "catapult", "knight"}`.
  - Cannot mask ALL trainable units of `cfg.ruleset` (at least 1 trainable unit must remain).
- `mask_rewards`: must be a `list` of unique `str`, each in the 8 known rewards
  (`{"workshop", "explorer", "city_wall", "resources", "population_growth", "border_growth", "park", "super_unit"}`).
  - Cannot mask both options of any pair in `REWARD_PAIRS` (e.g., `["park", "super_unit"]` raises
    `ValueError`), guaranteeing `ChooseReward` always has a legal option.

### 3. `ActionFilter` Semantics (`masking.py`)

- `ActionFilter(spec, *, mask_kinds=(), mask_args=None)`:
  - Stores `num_actors`, `num_kinds`, `num_tiles`, `mask_kinds: frozenset[int]`,
    `mask_args: dict[int, frozenset[int]]` (only keeping non-empty arg masks for kinds not already in
    `mask_kinds`).
  - `is_noop` is `True` iff `not mask_kinds and not mask_args`.
- `ActionFilter.from_config(cfg, spec)`:
  - Reads `mask_train_units = getattr(cfg, "mask_train_units", ())` and
    `mask_rewards = getattr(cfg, "mask_rewards", ())`.
  - Returns `None` if both are empty.
  - Otherwise maps unit names via `spec["unit_types"].index(name)` under `kind = spec["action_types"].index("train")`
    and reward names via `spec["rewards"].index(name)` under `kind = spec["action_types"].index("choose_reward")`,
    returning an `ActionFilter`. Raises `ValueError` on unknown names.
- `ActionFilter.v1_only(v1_spec, v2_spec)`:
  - Validates `list(v2_spec["action_types"][:k1]) == list(v1_spec["action_types"])`.
  - Masks all `k in range(k1, k2)` in `mask_kinds`, and for each `k < k1` with `v1_arg_lens[k] < v2_arg_lens[k]`,
    masks `range(v1_arg_lens[k], v2_arg_lens[k])` in `mask_args[k]`.
- 3-stage filtering (`wrap_masks_fn`, `filter_single`, `wrap_vec_env`):
  - `arg` stage: zeroes every index in `mask_args.get(kind, ())` (and all args if `kind in mask_kinds`).
  - `kind` stage: zeroes every `k in mask_kinds`, and for every `k in mask_args` where `raw_km[k]` is
    True, zeroes `km[k]` if the filtered `arg_mask(actor, k)` has no True entries.
  - `actor` stage: for every `a` where `raw_am[a]` is True, zeroes `am[a]` if the filtered `kind_mask(a)`
    has no True entries.
  - Caches filtered `kind_mask` within a single `act` call so `actor` and `kind` stages do not repeat
    Rust calls.
- **Safety guarantee:** Because `EndTurn` is never masked by `from_config` and no complete reward pair
  can be masked, every non-terminal state retains at least one legal `(actor, kind, arg)`.

### 4. Integration Across Rollout, Self-Play, Anchors & Eval

- `collect_rollout`, `collect_rollout_interleaved`, `collect_rollout_stream`: accept optional
  `action_filter=None`. When non-None, filter masks passed to `net.act(...)`, so `buffer.{actor,kind,arg}_mask`
  and `buffer.logp` automatically reflect the filtered distribution and `train_update` needs no extra
  masking logic.
- `net_batch_policy`, `net_policy`, `stacked_batch_policy`: accept optional `action_filter=None`.
- `SelfPlayVecEnv`:
  - `Entry` adds `action_filter: Any | None = None` (default `None`).
  - `_stack_entries()` and `tick()` treat any entry with `net_template is not None or action_filter is not None`
    as non-stackable (dispatched via `self._policy(entry)` using its own `net_template` and
    `action_filter`!), while learner's own `snap_*` entries use the learner's `action_filter` cleanly
    (both in per-snapshot and stacked modes).
- `train.py`:
  - Builds `learner_filter = ActionFilter.from_config(cfg, spec)`.
  - Loads each pinned anchor with `anchor_filter = ActionFilter.from_config(anchor_ck.cfg, anchor_spec)`
    stored on its `Entry` (so e.g. an unmasked learner plays against a masked `no_warrior` anchor, and a
    masked `no_warrior` learner plays against an unmasked `revised` anchor!).
  - Uses `learner_filter` for rollouts, learner snapshots, in-training suite/eval/ratings, and
    `finish_selfplay` (anchors in `finish_selfplay` use their own `e.action_filter`).
- `suite.main`, `tournament.main`, `experiment._Evaluator`, `telemetry.main`: derive
  `ActionFilter.from_config(ck.cfg, ck.spec)` automatically for each loaded checkpoint.
- Exact mid-run resume holds for `discount_mode="turn"` + `mask_train_units` + `mask_rewards` + pinned
  anchors.

### 5. Shipped Configs & Experiment Specs

- `python/configs/v2_selfplay_turn_unshaped.json`: same M23 revised self-play settings as
  `v2_selfplay_revised.json` except `shaping_weight: 0.0`, `shaping_anneal_steps: null`,
  `discount_mode: "turn"`, `gamma: 0.99`, `gae_lambda: 0.95`.
- `python/experiments/exploiter24.json`:
  - `name: "exploiter24"`, `base_config: "python/configs/v2_selfplay_turn_unshaped.json"`,
    `init_checkpoint: "runs/exp/transfer22/distill_v2/seed1/ckpt_final.pt"`,
    `reference: "runs/exp/selfplay23/revised/seed1/ckpt_final.pt"`, `seeds: [1, 2, 3]`,
    `total_steps: 10000000`, `primary: ["elo_vs_ref", "rush_e0"]`.
  - Arms (all pin `selfplay23/revised/seed1/ckpt_final.pt` in `anchor_checkpoints`):
    - `turn_unshaped`: `{ "anchor_checkpoints": ["runs/exp/selfplay23/revised/seed1/ckpt_final.pt"] }`
    - `no_warrior`: `{ "anchor_checkpoints": ["runs/exp/selfplay23/revised/seed1/ckpt_final.pt"], "mask_train_units": ["warrior"], "mask_rewards": ["park"] }`
    - `no_warrior_ent02`: same as `no_warrior` + `"ent_coef": 0.02`.
- `python/experiments/league24.json`:
  - `name: "league24"`, `base_config: "python/configs/v2_selfplay_turn_unshaped.json"`,
    `init_checkpoint: "runs/exp/selfplay23/revised/seed1/ckpt_final.pt"`,
    `reference: "runs/exp/selfplay23/revised/seed1/ckpt_final.pt"`, `seeds: [1, 2, 3]`,
    `total_steps: 10000000`, `primary: ["elo_vs_ref", "rush_e0"]`.
  - Arms (unmasked `mask_train_units=[]`, `mask_rewards=[]`):
    - `league_anchors`: pins both `runs/exp/selfplay23/revised/seed1/ckpt_final.pt` and
      `runs/exp/exploiter24/no_warrior/seed1/ckpt_final.pt` in `anchor_checkpoints`.
    - `turn_unshaped_only`: pins only `runs/exp/selfplay23/revised/seed1/ckpt_final.pt` (control
      isolating the value of the `no_warrior` specialist anchor!).

## Tests (Phase A)

Write `python/tests/rl/test_m24_exploiter.py` covering:
1. **Turn-boundary GAE (`compute_gae` & `compute_gae_segments`):**
   - Hand-calculated multi-turn traces proving exact intra-turn telescoping (`step_g = 1, step_gl = 1`)
     and exact turn-boundary decay (`gamma`, `gamma * lam` on `turn_end=True`), with `terminated`,
     `truncated`, and `segment_end` boundaries.
   - `turn_end=None` exact parity with pre-M24 GAE; `turn_end` all-True exact parity with per-action GAE;
     shape-mismatch `ValueError`.
2. **`PPOConfig` validation & shipped configs:**
   - Defaults (`discount_mode="action"`, `mask_train_units=[]`, `mask_rewards=[]`), JSON round-trip.
   - Every validation error: invalid `discount_mode`, unknown unit, `super_unit`, v2 unit under `v1`,
     masking all trainable units, duplicate unit/reward, unknown reward, masking any complete pair in
     `REWARD_PAIRS` (all 4 pairs).
   - Shipped `v2_selfplay_turn_unshaped.json`, `exploiter24.json`, `league24.json` load cleanly and
     legacy configs (`selfplay.json`, `v2_selfplay.json`, `v2_selfplay_revised.json`) are untouched.
3. **`ActionFilter` unit & full-game tests:**
   - `from_config` returns `None` when empty; maps `mask_train_units` / `mask_rewards` accurately;
     `v1_only` matches `telemetry.v1_only_batch_policy`.
   - Full v2 games with `mask_train_units=["warrior"]`, `mask_rewards=["park"]`: NEVER emits `Train(warrior)`
     or `ChooseReward(park)`, never hits an all-False mask (including cities where only `warrior` is
     affordable), and `ChooseReward` at level 5+ always selects `super_unit`.
   - `wrap_vec_env` works on `SyncVecEnv` (`collect_rollout` in curriculum mode).
4. **Cross-filter self-play & anchor isolation:**
   - Masked learner (`mask_train_units=["warrior"]`) playing against an unmasked pinned anchor
     (and vice versa: unmasked learner playing against a masked `no_warrior` pinned anchor!) under
     `opponent_forward="auto"` and `"stacked"` — confirming learner obeys its filter, anchor obeys
     its own filter, and `StackedSnapshots` never mixes mismatched filters.
5. **End-to-end CPU `train.run` + exact resume + eval/tournament/telemetry:**
   - Tiny v2 `train.run` with `discount_mode="turn"`, `shaping_weight=0.0`, `rollout="stream"`,
     `mask_train_units=["warrior"]`, `mask_rewards=["park"]`, and an unmasked pinned anchor:
     - Runs to completion, never trains a Warrior or picks Park in any rollout or eval game, writes
       `ckpt_final.pt`, `pool/anchor_0.pt`, `tournament.json`.
     - Exact bit-for-bit mid-run resume.
     - `telemetry.collect_telemetry` / `telemetry.main`, `suite.main`, and `tournament.main` automatically
       apply the saved checkpoint's `ActionFilter` (0 Warriors trained, 0 Parks chosen), while loading
       the same weights into an unmasked config (`--init-checkpoint`) allows Warriors again.
     - Unchanged v1 `rules_hash` (`a8b52b91eae34503`) and `obs_hash(11)` (`d5f9b1033cfd55ca`).

## Definition of done

`pixi run check` exits 0 (`.git/tests-lock`, `cargo fmt`, `cargo clippy -D warnings`, all Rust tests,
all Python tests, all RL tests including `test_m24_exploiter.py`), zero Rust/hash/legacy-config/existing-test
changes, and `/review 24` passes with 0 blocking defects.
