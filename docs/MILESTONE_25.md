# Milestone 25: Per-Kind Stage-3 Entropy & Selective Enum-Head Reset

Pure-Python RL milestone addressing rare macro-head logit collapse identified in the M22–M24
telemetry (`docs/RL_REPORT.md`):

1. **Per-kind stage-3 entropy bonus (`arg_ent_coef_by_kind` + `arg_ent_anneal_steps`):**
   - `research` (~1.5% of steps) and level-5+ `choose_reward` (~0.2% of steps) receive 40–300x less
     entropy gradient per minibatch than `move`/`attack` (~63% of steps). Raising global `ent_coef`
     adds noise to spatial tactics without reviving rare macro heads (M24 `no_warrior_ent02`).
   - Allow overriding the stage-3 (`h_arg`) entropy coefficient per argument-bearing action kind
     (e.g. `{"research": 0.15, "train": 0.05, "choose_reward": 0.25}`), leaving `h_actor`, `h_kind`,
     and unspecified kinds at `cfg.ent_coef`, with optional linear annealing back to `cfg.ent_coef`
     over `arg_ent_anneal_steps`.
   - Log exact per-kind stage-3 entropy (`entropy_arg_<kind>`) in `train_update` metrics /
     `metrics.jsonl` for every configured kind.
2. **Selective enum-head re-initialization on warm-start (`reset_enum_heads`):**
   - Warm-starting from `revised` or `distill_v2` inherits strongly peaked logits on rare enum heads
     (`0% free_spirit`, `0% super_unit`, `97% warrior`).
   - Allow surgically re-initializing named enum `nn.Linear` layers in `net.arg_head.enum` (using
     CleanRL orthogonal init with gain `0.01` and zero bias) on fresh start right after loading
     `init_checkpoint` / `warm_start_checkpoint`, while preserving 100% of `trunk`, `value_head`,
     `actor_head`, `kind_head`, `arg_head.c`, and all `move`/`attack` tile heads. Never applied on
     `--resume`.
3. **3-arm exploration experiment (`python/experiments/explore25.json`):**
   - Built on M24's winning `league_anchors` setup (`v2_selfplay_turn_unshaped.json`,
     `init_checkpoint` & `reference` = `selfplay23/revised/seed1/ckpt_final.pt`, pinned anchors =
     `[revised/seed1, exploiter24/no_warrior/seed1]`, 3 seeds × 10M steps).
   - Three arms isolating `#1`, `#2`, and `#1 + #2`:
     - `macro_ent`: `arg_ent_coef_by_kind` (`research: 0.15`, `train: 0.05`, `choose_reward: 0.25`),
       `arg_ent_anneal_steps: 5_000_000`.
     - `reset_macro_ent`: same `arg_ent_coef_by_kind` + `arg_ent_anneal_steps`, plus
       `reset_enum_heads: ["research", "train", "choose_reward"]`.
     - `reset_only`: `reset_enum_heads: ["research", "train", "choose_reward"]` with default
       `ent_coef: 0.01`.

**The hard constraint:** zero changes to `crates/`, `data/`, `obs_hash`, `rules_hash`, legacy configs
(`selfplay.json`, `v2_selfplay.json`, `v2_selfplay_revised.json`, `v2_selfplay_turn_unshaped.json`),
or pre-existing tests. When `arg_ent_coef_by_kind={}`, `arg_ent_anneal_steps=None`, and
`reset_enum_heads=[]` (defaults), every existing M10–M24 training and evaluation path is bit-for-bit
identical.

## In scope

1. `python/polytopia_rl/config.py`:
   - Add fields to `PPOConfig`:
     - `arg_ent_coef_by_kind: dict[str, float] = field(default_factory=dict)`
     - `arg_ent_anneal_steps: int | None = None`
     - `reset_enum_heads: list[str] = field(default_factory=list)`
   - Validate all three in `PPOConfig.from_json` (and update its docstring).
2. `python/polytopia_rl/model.py`:
   - Add `PolicyNet.reset_enum_heads(self, kind_names: Collection[str], spec: dict) -> None`.
3. `python/polytopia_rl/ppo.py`:
   - Store `self.action_types: tuple[str, ...] = tuple(spec["action_types"])` on `RolloutBuffer`.
   - Add `arg_ent_schedule(update: int, by_kind: dict[str, float], base_ent_coef: float, anneal_updates: int | None) -> dict[str, float]`.
   - Extend `ppo_loss(..., *, entropy_bonus: Tensor | None = None)` so per-sample weighted entropy
     can be supplied while keeping `out.entropy` as the unweighted total entropy `entropy.mean()`.
   - Extend `train_update(..., arg_ent_coefs: dict[str, float] | None = None)` to apply per-kind
     stage-3 entropy weights and log `entropy_arg_<kind>` metrics.
4. `python/polytopia_rl/train.py`:
   - On fresh start (`resume is None`), right after loading `init_checkpoint` / `warm_start_checkpoint`
     (and before `pool.add(net.state_dict(), 0)`), call `net.reset_enum_heads(cfg.reset_enum_heads, spec)`
     when `cfg.reset_enum_heads` is non-empty. Never call on `resume is not None`.
   - Compute `arg_ent_anneal_updates` (using `max(1, arg_ent_anneal_steps // batch)` when set, matching
     `shaping_anneal_updates`) and pass `arg_ent_coefs=arg_ent_schedule(...)` to `train_update` on
     each update when `cfg.arg_ent_coef_by_kind` is non-empty.
5. Shipped experiment spec:
   - `python/experiments/explore25.json`.

## Out of scope

Running GPU training runs (owner runs on `wsl`); modifying Rust (`crates/`), `data/`, `obs_hash`,
`rules_hash`, legacy configs, `ActionFilter`, or pre-existing tests; resetting `trunk`, `value_head`,
`actor_head`, `kind_head`, or tile heads; map-size resizing or PBT.

## Public API (fixed so tests can import it)

```python
# python/polytopia_rl/model.py (method on PolicyNet)
def reset_enum_heads(self, kind_names: Collection[str], spec: dict) -> None: ...
```

```python
# python/polytopia_rl/ppo.py
def arg_ent_schedule(
    update: int,
    by_kind: dict[str, float],
    base_ent_coef: float,
    anneal_updates: int | None,
) -> dict[str, float]: ...

def ppo_loss(
    new_logp,
    old_logp,
    adv,
    new_value,
    old_value,
    returns,
    entropy,
    cfg,
    *,
    entropy_bonus: Tensor | None = None,
) -> LossOut: ...

def train_update(
    net,
    optimizer,
    buffer: RolloutBuffer,
    cfg,
    generator: torch.Generator,
    *,
    teacher=None,
    teacher_spec: dict | None = None,
    student_spec: dict | None = None,
    distill_coef: float = 0.0,
    arg_ent_coefs: dict[str, float] | None = None,
) -> dict: ...
```

## Rules

### 1. `PPOConfig` Fields & Validation (`config.py`)

New fields and defaults:
- `arg_ent_coef_by_kind: dict[str, float] = field(default_factory=dict)`
- `arg_ent_anneal_steps: int | None = None`
- `reset_enum_heads: list[str] = field(default_factory=list)`

Valid action-kind sets per ruleset:
- Argument-bearing kinds (`_ARG_KINDS`):
  - `ruleset == "v1"`: `{"move", "attack", "train", "choose_reward", "site", "research"}`
  - `ruleset == "v2"`: `{"move", "attack", "train", "choose_reward", "site", "research", "build_building", "build_monument"}`
- Enum kinds (`_ENUM_KINDS`):
  - `ruleset == "v1"`: `{"train", "choose_reward", "site", "research"}`
  - `ruleset == "v2"`: `{"train", "choose_reward", "site", "research", "build_building", "build_monument"}`

Validation in `PPOConfig.from_json`:
- `arg_ent_coef_by_kind`:
  - Must be a `dict` (`ValueError` otherwise).
  - Every key must be a `str` in `_ARG_KINDS[cfg.ruleset]` (reject unknown kinds, v2 kinds under `v1`,
    and arg-less kinds like `"end_turn"`, `"capture"`, `"build_road"`).
  - Every value must be an `int` or `float` (and NOT a `bool`), finite (`math.isfinite`), and `>= 0.0`.
  - Normalize stored values to `float` (or keep numeric; `float(v)` ensures clean JSON/type consistency).
- `arg_ent_anneal_steps`:
  - Must be `None` or an `int` (not `bool`) strictly `> 0` (`ValueError` otherwise).
- `reset_enum_heads`:
  - Must be a `list` of unique `str`, each in `_ENUM_KINDS[cfg.ruleset]` (reject duplicates, tile kinds
    `"move"` / `"attack"`, arg-less kinds, unknown kinds, and v2 kinds under `v1`).

### 2. Selective Enum-Head Reset (`model.py` & `train.py`)

- `PolicyNet.reset_enum_heads(self, kind_names: Collection[str], spec: dict) -> None`:
  - Works for both `arch="v1"` (`ArgHead`) and `arch="v2"` (`ArgHeadV2`).
  - Validates that every `name` in `kind_names` is in `spec["action_types"]` and its index `k` is in
    `self.arg_head.enum_kinds`; raises `ValueError` otherwise (before mutating any weights).
  - Rejects duplicate names in `kind_names` (`ValueError`).
  - If `kind_names` is empty, returns immediately without consuming any RNG draws.
  - For each `name` in `kind_names` (in the order provided), locates `layer = self.arg_head.enum[idx]`
    where `self.arg_head.enum_kinds[idx] == k`, and re-initializes `layer` with `_init(layer, 0.01)`
    (orthogonal weight init with gain `0.01`, zero bias) under `torch.no_grad()`.
  - Does NOT touch `trunk`, `value_head`, `actor_head`, `kind_head`, `arg_head.context`,
    `arg_head.kind_embed`, `arg_head.c`, `arg_head.tile_keys`, `arg_head.tile_bias`, `arg_head.q_norm`,
    `arg_head.k_norms`, `arg_head.rel_bias`, or any non-selected enum head.
- In `train.py`:
  - On fresh start (`resume is None`), right after `net.load_state_dict(ck.model)` (for `init_checkpoint`)
    or `load_warm_start(net, warm_start, spec)` (for `warm_start_checkpoint`) — or on scratch start if
    `cfg.reset_enum_heads` is non-empty — call `net.reset_enum_heads(cfg.reset_enum_heads, spec)` when
    `cfg.reset_enum_heads` is non-empty.
  - When `cfg.reset_enum_heads` is empty, do NOT call `reset_enum_heads` (zero extra RNG draws).
  - On `resume is not None`, NEVER call `reset_enum_heads` so mid-run resume stays bit-for-bit identical.

### 3. Per-Kind Stage-3 Entropy Schedule & Loss (`ppo.py` & `train.py`)

- `arg_ent_schedule(update, by_kind, base_ent_coef, anneal_updates)`:
  - If `anneal_updates is not None and anneal_updates <= 0`: raise `ValueError`.
  - If `not by_kind`: return `{}`.
  - For each `(kind_name, start_coef)` in `by_kind.items()`, linearly anneals from `float(start_coef)`
    at `update == 1` to `float(base_ent_coef)` at `update >= 1 + anneal_updates`, using the exact same
    formula as `pfsp.shaping_schedule(update, float(start_coef), float(base_ent_coef), anneal_updates)`
    (constant `float(start_coef)` when `anneal_updates is None`).
- `ppo_loss(..., *, entropy_bonus: Tensor | None = None)`:
  - `ent = entropy.mean()` always reports the unweighted mean total entropy.
  - `ent_term = cfg.ent_coef * ent if entropy_bonus is None else entropy_bonus.mean()`.
  - `total = pg + cfg.vf_coef * v_loss - ent_term`.
  - When `entropy_bonus is None`, executes the exact pre-M25 arithmetic.
- `train_update(..., arg_ent_coefs: dict[str, float] | None = None)`:
  - Resolves `active_coefs = cfg.arg_ent_coef_by_kind` (via `getattr(cfg, "arg_ent_coef_by_kind", None)`)
    when `arg_ent_coefs is None`, else uses `arg_ent_coefs`.
  - When `active_coefs` is empty/None: passes `entropy_bonus=None` to `ppo_loss` and does not add
    `entropy_arg_<kind>` keys to the returned metrics (exact M10–M24 parity).
  - When `active_coefs` is non-empty:
    - Validates every key is in `buffer.action_types` (raises `ValueError` otherwise) and every value is
      finite and `>= 0.0` (raises `ValueError` otherwise).
    - Builds a 1-D `float32` tensor `arg_coef_vec` of length `len(buffer.action_types)` on
      `buffer.device`, filled with `float(cfg.ent_coef)` and overwritten at each specified kind index
      with `float(coef)`.
    - For each minibatch:
      `mb_kinds = flat["kinds"][idx]`
      `ent_bonus = cfg.ent_coef * (ev.head_entropy["actor"] + ev.head_entropy["kind"]) + arg_coef_vec[mb_kinds] * ev.head_entropy["arg"]`
      and passes `entropy_bonus=ent_bonus` to `ppo_loss`.
    - For each `kind_name` in `sorted(active_coefs)`:
      accumulates `sum(ev.head_entropy["arg"][mb_kinds == k])` and `count(mb_kinds == k)` across all
      executed minibatches (stopping early with `target_kl` if triggered), and records
      `metrics[f"entropy_arg_{kind_name}"] = float(s / c)` if `c > 0` else `None`.
- In `train.py`:
  - Computes `arg_ent_anneal_steps = getattr(cfg, "arg_ent_anneal_steps", None)` and
    `arg_ent_anneal_updates = max(1, arg_ent_anneal_steps // batch) if arg_ent_anneal_steps is not None else None`.
  - Each update, if `getattr(cfg, "arg_ent_coef_by_kind", None)`: computes
    `cur_arg_ent = arg_ent_schedule(update, cfg.arg_ent_coef_by_kind, cfg.ent_coef, arg_ent_anneal_updates)`
    and passes `arg_ent_coefs=cur_arg_ent` to `train_update`. Otherwise passes `arg_ent_coefs=None`.

### 4. Shipped Experiment Spec (`python/experiments/explore25.json`)

- `name`: `"explore25"`
- `base_config`: `"python/configs/v2_selfplay_turn_unshaped.json"`
- `init_checkpoint`: `"runs/exp/selfplay23/revised/seed1/ckpt_final.pt"`
- `reference`: `"runs/exp/selfplay23/revised/seed1/ckpt_final.pt"`
- `seeds`: `[1, 2, 3]`
- `total_steps`: `10000000`
- `primary`: `["elo_vs_ref", "rush_e0"]`
- `suite_seeds`: `200`, `tournament_seeds`: `100`, `eval_checkpoints`: `3`, `h2h_seeds`: `100`
- Common pinned anchors in every arm:
  `["runs/exp/selfplay23/revised/seed1/ckpt_final.pt", "runs/exp/exploiter24/no_warrior/seed1/ckpt_final.pt"]`
- Three arms:
  - `macro_ent`: pinned anchors + `arg_ent_coef_by_kind: {"research": 0.15, "train": 0.05, "choose_reward": 0.25}` + `arg_ent_anneal_steps: 5000000`.
  - `reset_macro_ent`: same as `macro_ent` + `reset_enum_heads: ["research", "train", "choose_reward"]`.
  - `reset_only`: pinned anchors + `reset_enum_heads: ["research", "train", "choose_reward"]`.

## Tests (Phase A)

Write `python/tests/rl/test_m25_explore.py` covering:
1. **`PPOConfig` validation & shipped specs:**
   - Defaults (`arg_ent_coef_by_kind={}`, `arg_ent_anneal_steps=None`, `reset_enum_heads=[]`), JSON round-trip.
   - Validation errors: non-dict `arg_ent_coef_by_kind`, unknown kind, v2 kind under `v1` (e.g.
     `build_building`), arg-less kind (`end_turn`, `build_road`), negative / `NaN` / `inf` / `bool`
     values; `arg_ent_anneal_steps <= 0` or `bool`; non-list `reset_enum_heads`, duplicate names,
     tile kinds (`move`, `attack`), arg-less kinds, unknown kinds, v2 enum kind under `v1`.
   - `python/experiments/explore25.json` loads via `experiment.load_spec` with all 3 arms validating
     cleanly via `PPOConfig`; legacy configs (`selfplay.json`, `v2_selfplay.json`,
     `v2_selfplay_revised.json`, `v2_selfplay_turn_unshaped.json`) are untouched.
2. **Selective enum-head reset (`PolicyNet.reset_enum_heads`):**
   - Both `arch="v1"` and `arch="v2"` on v2 spec (and `arch="v1"` on v1 spec):
     - Resetting `["research", "choose_reward"]` replaces ONLY those exact `arg_head.enum[i]` weights
       and zeroes their biases (producing near-uniform logits on those kinds, `|logit| < 0.5`), while
       EVERY other parameter tensor in `trunk`, `value_head`, `actor_head`, `kind_head`, `arg_head.c`,
       `tile_keys`/`rel_bias`, and untouched enum heads (`train`, `site`, `build_building`,
       `build_monument`) is bit-for-bit unchanged.
     - Exact forward parity on `actor_logits`, `kind_logits`, `value`, and `arg_logits` for untouched
       kinds (`move`, `attack`, `train`).
     - Validation errors on unknown kind, tile kind (`move`), arg-less kind (`end_turn`), duplicate name
       — and verifies atomicity (no partial weight mutation on error).
     - Empty `kind_names=[]` is a no-op that consumes zero torch RNG draws.
3. **Per-kind arg entropy schedule & PPO loss (`arg_ent_schedule`, `ppo_loss`, `train_update`):**
   - `arg_ent_schedule`: constant when `anneal_updates is None`; linear interpolation at `update=1`,
     midpoint, `1 + anneal_updates`, and clamped past end; `ValueError` on `anneal_updates <= 0`;
     empty dict returns `{}`.
   - `ppo_loss`: hand-calculated `total = pg + vf_coef * v_loss - entropy_bonus.mean()` while
     `out.entropy == entropy.mean()` (unweighted); exact parity when `entropy_bonus is None`.
   - `train_update`:
     - Hand-verified gradient/loss difference: setting `arg_ent_coef_by_kind={"research": 10.0}` produces
       a much larger gradient on `arg_head.enum[research]` than default `0.01`, while leaving gradients
       from `move`/`attack` arg entropy unchanged (and when `arg_ent_coef_by_kind` sets all kinds equal
       to `cfg.ent_coef`, total loss matches default `arg_ent_coef_by_kind={}` up to float tolerance).
     - `metrics` logs exact weighted `entropy_arg_<kind>` for each configured kind (and `None` when a
       configured kind has 0 rows in the rollout buffer), and omits `entropy_arg_*` when
       `arg_ent_coef_by_kind` is empty.
     - Validation errors on unknown kind or negative/non-finite override passed to `train_update`.
4. **End-to-end CPU `train.run` + exact resume + parity:**
   - Warm-start via `init_checkpoint` with `reset_enum_heads=["research", "choose_reward"]` resets only
     those heads at step 0 (proven by comparing a peaked checkpoint's step-0 action/logits or initial
     `research`/`choose_reward` entropy vs a non-reset run).
   - Tiny v2 self-play `train.run` with `discount_mode="turn"`, `rollout="stream"`,
     `arg_ent_coef_by_kind={"research": 0.15, "train": 0.05, "choose_reward": 0.25}`,
     `arg_ent_anneal_steps=...`, and `reset_enum_heads=["research", "choose_reward"]`:
     - Runs cleanly, logs `entropy_arg_research`, `entropy_arg_train`, `entropy_arg_choose_reward`
       in `metrics.jsonl`.
     - Exact bit-for-bit mid-run `--resume` (verifying `reset_enum_heads` is NOT re-applied on resume
       and `arg_ent_schedule` resumes at the exact `update` counter).
   - Default-config (`arg_ent_coef_by_kind={}`, `reset_enum_heads=[]`) bit-for-bit parity and unchanged
     v1 `rules_hash` (`a8b52b91eae34503`) and `obs_hash(11)` (`d5f9b1033cfd55ca`).

## Definition of done

`pixi run check` exits 0 (`.git/tests-lock`, `cargo fmt`, `cargo clippy -D warnings`, all Rust tests,
all Python tests, all RL tests including `test_m25_explore.py`), zero Rust/hash/legacy-config/existing-test
changes, and `/review 25` passes with 0 blocking defects.
