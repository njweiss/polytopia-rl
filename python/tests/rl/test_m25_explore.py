"""Milestone 25 tests: per-kind stage-3 entropy bonus/annealing & selective enum-head reset."""

from __future__ import annotations

import copy
import json
import math
import pathlib

import polytopia_sim as ps
import pytest
import torch

from polytopia_rl import experiment, train
from polytopia_rl.checkpoint import load_checkpoint, save_checkpoint
from polytopia_rl.config import PPOConfig, load_config
from polytopia_rl.model import PolicyNet
from polytopia_rl.pfsp import shaping_schedule
from polytopia_rl.ppo import RolloutBuffer, arg_ent_schedule, ppo_loss, train_update

REPO = pathlib.Path(__file__).resolve().parents[3]
CONFIGS = REPO / "python" / "configs"
EXPERIMENTS = REPO / "python" / "experiments"

V1_ARG_KINDS = ("move", "attack", "train", "choose_reward", "site", "research")
V2_ARG_KINDS = ("move", "attack", "train", "choose_reward", "site", "research", "build_building", "build_monument")
V1_ENUM_KINDS = ("train", "choose_reward", "site", "research")
V2_ENUM_KINDS = ("train", "choose_reward", "site", "research", "build_building", "build_monument")


def _v1_spec(size: int = 6) -> dict:
    return dict(ps.Env(size=size, ruleset="v1").spec())


def _v2_spec(size: int = 6) -> dict:
    return dict(ps.Env(size=size, ruleset="v2").spec())


def _tiny_net(spec: dict, seed: int = 0, arch: str = "v2", width: int = 16) -> PolicyNet:
    torch.manual_seed(seed)
    return PolicyNet(spec, width=width, blocks=1, arch=arch)


def _jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _untimed(row: dict) -> dict:
    return {k: v for k, v in row.items() if "sps" not in k and "time" not in k}


def _same_state(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _peak_enum_heads(net: PolicyNet, scale: float = 20.0, bias_val: float = 50.0) -> None:
    """Strongly peak every enum head in `net` so resets produce an unmistakable difference."""
    with torch.no_grad():
        for head in net.arg_head.enum:
            head.weight.mul_(scale)
            head.bias.zero_()
            head.bias[0] = bias_val


def _sample_inputs(spec: dict, batch: int = 3, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    board = torch.randn(batch, spec["channels"], spec["height"], spec["width"], generator=g)
    glob = torch.randn(batch, spec["globals"], generator=g)
    actors = torch.randint(0, spec["num_actors"], (batch,), generator=g)
    return board, glob, actors


def _make_constructed_buffer(net: PolicyNet, spec: dict, kind_names: list[str]) -> RolloutBuffer:
    """Build a 1-step-per-row `RolloutBuffer` (num_steps=len, num_envs=1) with non-degenerate masks."""
    n = len(kind_names)
    buf = RolloutBuffer(n, 1, spec, device="cpu")
    n_tiles = spec["height"] * spec["width"]
    action_types = spec["action_types"]
    arg_lens = spec["arg_lens"]

    with torch.no_grad():
        g = torch.Generator().manual_seed(13)
        buf.board.copy_(torch.randn(n, 1, spec["channels"], spec["height"], spec["width"], generator=g))
        buf.globals.copy_(torch.randn(n, 1, spec["globals"], generator=g))

    buf.actor_mask[..., 0] = True
    buf.actor_mask[..., 1] = True
    buf.actors.zero_()
    for k_name in set(kind_names) | {"end_turn", "move"}:
        buf.kind_mask[..., action_types.index(k_name)] = True

    for t, k_name in enumerate(kind_names):
        k = action_types.index(k_name)
        buf.kinds[t, 0] = k
        buf.args[t, 0] = 0
        al = arg_lens[k]
        if al > 0:
            buf.arg_mask[t, 0, : min(4, al)] = True
        else:
            # Global/arg-less rows must keep actor in range; use global actor for end_turn.
            if k_name == "end_turn":
                buf.actors[t, 0] = 3 * n_tiles
                buf.actor_mask[t, 0, 3 * n_tiles] = True
        buf.rewards[t, 0] = 0.5 * ((t % 3) - 1) + 0.25
        buf.values[t, 0] = 0.1 * (t + 1)

    with torch.no_grad():
        ev = net.evaluate(
            buf.board.reshape(n, *buf.board.shape[2:]),
            buf.globals.reshape(n, -1),
            buf.actors.reshape(n),
            buf.kinds.reshape(n),
            buf.args.reshape(n),
            buf.actor_mask.reshape(n, -1),
            buf.kind_mask.reshape(n, -1),
            buf.arg_mask.reshape(n, -1),
        )
        buf.logp.copy_(ev.logp.reshape(n, 1))
    return buf


# ---------------------------------------------------------------- 1. PPOConfig & Shipped Specs


def test_ppo_config_m25_defaults_and_round_trip():
    default = PPOConfig()
    assert default.arg_ent_coef_by_kind == {}
    assert default.arg_ent_anneal_steps is None
    assert default.reset_enum_heads == []

    # Legacy JSON without M25 fields restores to exact defaults.
    legacy = json.loads(default.to_json())
    for k in ("arg_ent_coef_by_kind", "arg_ent_anneal_steps", "reset_enum_heads"):
        legacy.pop(k, None)
    assert PPOConfig.from_json(json.dumps(legacy)) == default

    # Valid v2 config round-trips cleanly and normalizes int values to float.
    cfg_v2 = PPOConfig(
        ruleset="v2",
        arch="v2",
        arg_ent_coef_by_kind={
            "research": 0.15,
            "train": 0,
            "choose_reward": 0.25,
            "move": 0.02,
            "build_building": 1,
            "build_monument": 0.1,
        },
        arg_ent_anneal_steps=5_000_000,
        reset_enum_heads=["research", "train", "choose_reward", "build_building", "build_monument"],
    )
    restored = PPOConfig.from_json(cfg_v2.to_json())
    assert restored == cfg_v2
    assert isinstance(restored.arg_ent_coef_by_kind["train"], float)
    assert isinstance(restored.arg_ent_coef_by_kind["build_building"], float)

    # Valid v1 config with all v1 enum/arg kinds round-trips cleanly.
    cfg_v1 = PPOConfig(
        ruleset="v1",
        arch="v1",
        arg_ent_coef_by_kind={k: 0.05 for k in V1_ARG_KINDS},
        arg_ent_anneal_steps=1,
        reset_enum_heads=list(V1_ENUM_KINDS),
    )
    assert PPOConfig.from_json(cfg_v1.to_json()) == cfg_v1

    cfg_v2_all = PPOConfig(
        ruleset="v2",
        arch="v2",
        arg_ent_coef_by_kind={k: 0.05 for k in V2_ARG_KINDS},
        arg_ent_anneal_steps=10,
        reset_enum_heads=list(V2_ENUM_KINDS),
    )
    assert PPOConfig.from_json(cfg_v2_all.to_json()) == cfg_v2_all


@pytest.mark.parametrize(
    "bad_fields",
    [
        # arg_ent_coef_by_kind type & key validation
        {"arg_ent_coef_by_kind": None},
        {"arg_ent_coef_by_kind": ["research"]},
        {"arg_ent_coef_by_kind": 0.1},
        {"arg_ent_coef_by_kind": {"nonexistent": 0.1}},
        {"ruleset": "v1", "arg_ent_coef_by_kind": {"build_building": 0.1}},
        {"ruleset": "v1", "arg_ent_coef_by_kind": {"build_monument": 0.1}},
        {"ruleset": "v1", "arg_ent_coef_by_kind": {"end_turn": 0.1}},
        {"ruleset": "v2", "arg_ent_coef_by_kind": {"end_turn": 0.1}},
        {"ruleset": "v2", "arg_ent_coef_by_kind": {"capture": 0.1}},
        {"ruleset": "v2", "arg_ent_coef_by_kind": {"build_road": 0.1}},
        {"ruleset": "v2", "arg_ent_coef_by_kind": {"disband": 0.1}},
        {"ruleset": "v2", "arg_ent_coef_by_kind": {"destroy": 0.1}},
        # arg_ent_coef_by_kind value validation
        {"arg_ent_coef_by_kind": {"research": -0.001}},
        {"arg_ent_coef_by_kind": {"research": float("nan")}},
        {"arg_ent_coef_by_kind": {"research": float("inf")}},
        {"arg_ent_coef_by_kind": {"research": float("-inf")}},
        {"arg_ent_coef_by_kind": {"research": True}},
        {"arg_ent_coef_by_kind": {"research": False}},
        {"arg_ent_coef_by_kind": {"research": "0.1"}},
        {"arg_ent_coef_by_kind": {"research": None}},
        # arg_ent_anneal_steps validation
        {"arg_ent_anneal_steps": 0},
        {"arg_ent_anneal_steps": -100},
        {"arg_ent_anneal_steps": False},
        {"arg_ent_anneal_steps": True},
        {"arg_ent_anneal_steps": 1.5},
        {"arg_ent_anneal_steps": "5000000"},
        # reset_enum_heads validation
        {"reset_enum_heads": None},
        {"reset_enum_heads": "research"},
        {"reset_enum_heads": {"research": 1}},
        {"reset_enum_heads": [0]},
        {"reset_enum_heads": ["research", "research"]},
        {"reset_enum_heads": ["unknown_kind"]},
        {"reset_enum_heads": ["move"]},
        {"reset_enum_heads": ["attack"]},
        {"reset_enum_heads": ["end_turn"]},
        {"reset_enum_heads": ["capture"]},
        {"ruleset": "v2", "reset_enum_heads": ["build_road"]},
        {"ruleset": "v1", "reset_enum_heads": ["build_building"]},
        {"ruleset": "v1", "reset_enum_heads": ["build_monument"]},
    ],
)
def test_ppo_config_m25_validation_errors(bad_fields):
    data = json.loads(PPOConfig().to_json())
    data.update(bad_fields)
    with pytest.raises(ValueError) as exc:
        PPOConfig.from_json(json.dumps(data))
    assert "unknown config keys" not in str(exc.value)


def test_shipped_m25_explore25_and_legacy_configs_untouched():
    exp25_path = EXPERIMENTS / "explore25.json"
    assert exp25_path.exists(), f"missing {exp25_path}"

    spec = experiment.load_spec(str(exp25_path))
    ref_ckpt = "runs/exp/selfplay23/revised/seed1/ckpt_final.pt"
    anchors = [
        "runs/exp/selfplay23/revised/seed1/ckpt_final.pt",
        "runs/exp/exploiter24/no_warrior/seed1/ckpt_final.pt",
    ]
    assert spec.name == "explore25"
    assert spec.base_config == "python/configs/v2_selfplay_turn_unshaped.json"
    assert spec.init_checkpoint == ref_ckpt
    assert spec.reference == ref_ckpt
    assert spec.seeds == [1, 2, 3]
    assert spec.total_steps == 10_000_000
    assert spec.primary == ["elo_vs_ref", "rush_e0"]
    assert spec.suite_seeds == 200
    assert spec.tournament_seeds == 100
    assert spec.eval_checkpoints == 3
    assert spec.h2h_seeds == 100
    assert list(spec.arms.keys()) == ["macro_ent", "reset_macro_ent", "reset_only"]

    arms = {
        arm: load_config(
            str(REPO / spec.base_config),
            [f"total_steps={spec.total_steps}"] + [f"{k}={json.dumps(v)}" for k, v in ov.items()],
        )
        for arm, ov in spec.arms.items()
    }
    expected_coefs = {"research": 0.15, "train": 0.05, "choose_reward": 0.25}
    expected_reset = ["research", "train", "choose_reward"]

    for arm_cfg in arms.values():
        assert arm_cfg.anchor_checkpoints == anchors
        assert arm_cfg.ruleset == "v2"
        assert arm_cfg.arch == "v2"
        assert arm_cfg.discount_mode == "turn"
        assert arm_cfg.shaping_weight == pytest.approx(0.0)

    assert arms["macro_ent"].arg_ent_coef_by_kind == expected_coefs
    assert arms["macro_ent"].arg_ent_anneal_steps == 5_000_000
    assert arms["macro_ent"].reset_enum_heads == []

    assert arms["reset_macro_ent"].arg_ent_coef_by_kind == expected_coefs
    assert arms["reset_macro_ent"].arg_ent_anneal_steps == 5_000_000
    assert arms["reset_macro_ent"].reset_enum_heads == expected_reset

    assert arms["reset_only"].arg_ent_coef_by_kind == {}
    assert arms["reset_only"].arg_ent_anneal_steps is None
    assert arms["reset_only"].reset_enum_heads == expected_reset
    assert arms["reset_only"].ent_coef == pytest.approx(0.01)

    for name in ("selfplay.json", "v2_selfplay.json", "v2_selfplay_revised.json", "v2_selfplay_turn_unshaped.json"):
        c = load_config(str(CONFIGS / name))
        assert c.arg_ent_coef_by_kind == {}
        assert c.arg_ent_anneal_steps is None
        assert c.reset_enum_heads == []


# ---------------------------------------------------------------- 2. Selective Enum-Head Reset


@pytest.mark.parametrize(("ruleset", "arch"), [("v2", "v2"), ("v2", "v1"), ("v1", "v1")])
def test_reset_enum_heads_surgical_v1_and_v2(ruleset, arch):
    spec = _v2_spec(size=6) if ruleset == "v2" else _v1_spec(size=6)
    net = _tiny_net(spec, seed=11, arch=arch, width=16)
    _peak_enum_heads(net, scale=20.0, bias_val=50.0)
    with torch.no_grad():
        net.arg_head.tile_bias.fill_(1.25)
        if arch == "v2":
            net.arg_head.rel_bias.fill_(-0.75)

    before = {name: p.detach().clone() for name, p in net.named_parameters()}
    board, glob, actors = _sample_inputs(spec, batch=4, seed=9)
    action_types = spec["action_types"]
    untouched_kinds = [k for k in ("move", "attack", "train", "site") if k in action_types]
    if ruleset == "v2":
        untouched_kinds.extend(["build_building", "build_monument"])

    with torch.no_grad():
        feats_before = net.trunk(board, glob)
        actor_before = net.actor_logits(feats_before)
        kind_before = net.kind_logits(feats_before, actors)
        value_before = net.value(feats_before)
        arg_before = {
            k_name: net.arg_logits(feats_before, actors, torch.full_like(actors, action_types.index(k_name)))
            for k_name in untouched_kinds
        }
        res_logits_before = net.arg_logits(feats_before, actors, torch.full_like(actors, action_types.index("research")))
        rew_logits_before = net.arg_logits(
            feats_before, actors, torch.full_like(actors, action_types.index("choose_reward"))
        )
    assert res_logits_before[:, : spec["arg_lens"][action_types.index("research")]].abs().max().item() > 10.0
    assert rew_logits_before[:, : spec["arg_lens"][action_types.index("choose_reward")]].abs().max().item() > 10.0

    torch.manual_seed(42)
    net.reset_enum_heads(["research", "choose_reward"], spec)

    res_idx = net.arg_head.enum_kinds.index(action_types.index("research"))
    rew_idx = net.arg_head.enum_kinds.index(action_types.index("choose_reward"))
    expected_changed = {
        f"arg_head.enum.{res_idx}.weight",
        f"arg_head.enum.{res_idx}.bias",
        f"arg_head.enum.{rew_idx}.weight",
        f"arg_head.enum.{rew_idx}.bias",
    }
    assert set(before.keys()) >= expected_changed

    for name, p in net.named_parameters():
        if name in expected_changed:
            assert not torch.equal(p, before[name]), f"{name} should have been re-initialized"
            if name.endswith(".bias"):
                assert torch.equal(p, torch.zeros_like(p)), f"{name} bias must be zeroed"
            else:
                # Orthogonal init with gain 0.01 (out_features <= in_features=16 for all enum heads).
                gram = p.detach() @ p.detach().T
                torch.testing.assert_close(gram, torch.eye(p.shape[0]) * (0.01**2), atol=1e-6, rtol=0.0)
        else:
            assert torch.equal(p, before[name]), f"{name} must remain bit-for-bit unchanged"

    with torch.no_grad():
        feats_after = net.trunk(board, glob)
        assert torch.equal(feats_after.fmap, feats_before.fmap)
        assert torch.equal(feats_after.g, feats_before.g)
        assert torch.equal(net.actor_logits(feats_after), actor_before)
        assert torch.equal(net.kind_logits(feats_after, actors), kind_before)
        assert torch.equal(net.value(feats_after), value_before)
        for k_name in untouched_kinds:
            k_t = torch.full_like(actors, action_types.index(k_name))
            assert torch.equal(net.arg_logits(feats_after, actors, k_t), arg_before[k_name]), k_name

        res_len = spec["arg_lens"][action_types.index("research")]
        rew_len = spec["arg_lens"][action_types.index("choose_reward")]
        res_logits_after = net.arg_logits(feats_after, actors, torch.full_like(actors, action_types.index("research")))
        rew_logits_after = net.arg_logits(
            feats_after, actors, torch.full_like(actors, action_types.index("choose_reward"))
        )
        assert res_logits_after[:, :res_len].abs().max().item() < 0.5
        assert rew_logits_after[:, :rew_len].abs().max().item() < 0.5


def test_reset_enum_heads_validation_atomicity_empty_and_order():
    v2_sp = _v2_spec(size=6)
    net_v2 = _tiny_net(v2_sp, seed=3, arch="v2", width=16)
    _peak_enum_heads(net_v2)
    snap_v2 = {k: v.detach().clone() for k, v in net_v2.state_dict().items()}

    # Atomicity: invalid second item must fail BEFORE mutating first item ("research").
    for bad_names in (
        ["research", "nonexistent_kind"],
        ["research", "move"],
        ["research", "attack"],
        ["research", "end_turn"],
        ["research", "build_road"],
        ["research", "research"],
    ):
        with pytest.raises(ValueError):
            net_v2.reset_enum_heads(bad_names, v2_sp)
        assert _same_state(net_v2.state_dict(), snap_v2), f"mutated weights on error for {bad_names}"

    # v2 enum kind rejected on v1 net + v1 spec.
    v1_sp = _v1_spec(size=6)
    net_v1 = _tiny_net(v1_sp, seed=4, arch="v1", width=16)
    snap_v1 = {k: v.detach().clone() for k, v in net_v1.state_dict().items()}
    with pytest.raises(ValueError):
        net_v1.reset_enum_heads(["research", "build_building"], v1_sp)
    assert _same_state(net_v1.state_dict(), snap_v1)

    # Empty collection is a no-op with zero torch RNG draws.
    rng_before = torch.get_rng_state()
    net_v2.reset_enum_heads([], v2_sp)
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert _same_state(net_v2.state_dict(), snap_v2)

    # Order provided is respected and arbitrary Collection[str] (tuple) is accepted.
    net_a = _tiny_net(v2_sp, seed=5, arch="v2", width=16)
    net_b = copy.deepcopy(net_a)
    torch.manual_seed(101)
    net_a.reset_enum_heads(("research", "choose_reward"), v2_sp)
    torch.manual_seed(101)
    net_b.reset_enum_heads(("choose_reward", "research"), v2_sp)
    res_idx = net_a.arg_head.enum_kinds.index(v2_sp["action_types"].index("research"))
    assert not torch.equal(net_a.arg_head.enum[res_idx].weight, net_b.arg_head.enum[res_idx].weight)


# ---------------------------------------------------------------- 3. Schedule, ppo_loss & train_update


def test_arg_ent_schedule_linear_clamping_and_validation():
    by_kind = {"research": 0.15, "train": 0.05, "choose_reward": 0.25}
    base = 0.01

    # Validation errors on non-positive anneal_updates (even when by_kind is empty).
    with pytest.raises(ValueError):
        arg_ent_schedule(1, by_kind, base, 0)
    with pytest.raises(ValueError):
        arg_ent_schedule(1, by_kind, base, -4)
    with pytest.raises(ValueError):
        arg_ent_schedule(1, {}, base, 0)

    # Empty dict returns {}.
    assert arg_ent_schedule(1, {}, base, None) == {}
    assert arg_ent_schedule(3, {}, base, 10) == {}

    # Constant when anneal_updates is None.
    for u in (1, 2, 100):
        out = arg_ent_schedule(u, {"research": 0.15, "train": 0}, base, None)
        assert out == {"research": pytest.approx(0.15), "train": pytest.approx(0.0)}
        assert isinstance(out["train"], float)

    # Hand-calculated linear schedule over anneal_updates=4:
    # update <= 1 -> start; update 2 -> 0.25 of the way; update 3 -> midpoint; update >= 5 -> base.
    assert arg_ent_schedule(0, by_kind, base, 4) == {
        "research": pytest.approx(0.15),
        "train": pytest.approx(0.05),
        "choose_reward": pytest.approx(0.25),
    }
    assert arg_ent_schedule(1, by_kind, base, 4) == {
        "research": pytest.approx(0.15),
        "train": pytest.approx(0.05),
        "choose_reward": pytest.approx(0.25),
    }
    assert arg_ent_schedule(2, by_kind, base, 4) == {
        "research": pytest.approx(0.115),
        "train": pytest.approx(0.04),
        "choose_reward": pytest.approx(0.19),
    }
    assert arg_ent_schedule(3, by_kind, base, 4) == {
        "research": pytest.approx(0.08),
        "train": pytest.approx(0.03),
        "choose_reward": pytest.approx(0.13),
    }
    for u in (5, 50):
        assert arg_ent_schedule(u, by_kind, base, 4) == {
            "research": pytest.approx(0.01),
            "train": pytest.approx(0.01),
            "choose_reward": pytest.approx(0.01),
        }

    # Exact parity with pfsp.shaping_schedule per kind.
    for u in range(1, 8):
        sched = arg_ent_schedule(u, by_kind, base, 4)
        for k, v in by_kind.items():
            assert sched[k] == pytest.approx(shaping_schedule(u, v, base, 4))


def test_ppo_loss_entropy_bonus_and_parity():
    cfg = PPOConfig(norm_adv=False, clip_vloss=True, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01)
    new_logp = torch.tensor([math.log(1.1), math.log(0.9)], dtype=torch.float32)
    old_logp = torch.tensor([0.0, 0.0], dtype=torch.float32)
    adv = torch.tensor([2.0, -1.0], dtype=torch.float32)
    new_value = torch.tensor([1.0, 3.0], dtype=torch.float32)
    old_value = torch.tensor([1.0, 3.0], dtype=torch.float32)
    returns = torch.tensor([2.0, 1.0], dtype=torch.float32)
    entropy = torch.tensor([1.0, 3.0], dtype=torch.float32, requires_grad=True)
    entropy_bonus = torch.tensor([0.1, 0.5], dtype=torch.float32, requires_grad=True)

    # Hand calculation:
    # pg = (-2.0*1.1 + 1.0*0.9)/2 = -0.65
    # v_loss = 0.5 * ((1-2)^2 + (3-1)^2)/2 = 1.25 -> vf_coef * v_loss = 0.625
    # out.entropy = mean([1.0, 3.0]) = 2.0 (unweighted)
    # entropy_bonus.mean() = 0.3
    # total = -0.65 + 0.625 - 0.3 = -0.325
    out = ppo_loss(new_logp, old_logp, adv, new_value, old_value, returns, entropy, cfg, entropy_bonus=entropy_bonus)
    assert out.pg.item() == pytest.approx(-0.65, abs=1e-6)
    assert out.value.item() == pytest.approx(1.25, abs=1e-6)
    assert out.entropy.item() == pytest.approx(2.0, abs=1e-6)
    assert out.total.item() == pytest.approx(-0.325, abs=1e-6)

    # Total loss differentiates wrt entropy_bonus, NOT entropy when entropy_bonus is provided.
    out.total.backward()
    torch.testing.assert_close(entropy_bonus.grad, torch.tensor([-0.5, -0.5]))
    assert entropy.grad is None

    # Exact parity between entropy_bonus=None and entropy_bonus=cfg.ent_coef * entropy.
    out_none = ppo_loss(new_logp, old_logp, adv, new_value, old_value, returns, entropy.detach(), cfg)
    out_eq = ppo_loss(
        new_logp,
        old_logp,
        adv,
        new_value,
        old_value,
        returns,
        entropy.detach(),
        cfg,
        entropy_bonus=cfg.ent_coef * entropy.detach(),
    )
    assert out_none.total.item() == pytest.approx(-0.65 + 0.625 - 0.01 * 2.0, abs=1e-6)
    assert out_eq.total.item() == pytest.approx(out_none.total.item(), abs=1e-7)
    assert out_eq.entropy.item() == pytest.approx(out_none.entropy.item(), abs=1e-7)


def test_train_update_per_kind_weights_gradients_metrics_and_validation():
    v2_sp = _v2_spec(size=6)
    action_types = v2_sp["action_types"]
    buf = RolloutBuffer(2, 2, v2_sp)
    assert buf.action_types == tuple(action_types)

    net0 = _tiny_net(v2_sp, seed=19, arch="v2", width=16)
    # Bias enum & tile heads so policy is non-uniform and d(H_arg)/d(logits) is strongly non-zero.
    res_k = action_types.index("research")
    train_k = action_types.index("train")
    move_k = action_types.index("move")
    res_enum_idx = net0.arg_head.enum_kinds.index(res_k)
    train_enum_idx = net0.arg_head.enum_kinds.index(train_k)
    move_tile_idx = net0.arg_head.tile_kinds.index(move_k)
    with torch.no_grad():
        net0.arg_head.enum[res_enum_idx].bias[0] = 2.0
        net0.arg_head.enum[train_enum_idx].bias[0] = 2.0
        net0.arg_head.tile_bias[move_tile_idx] = 1.0

    # Buffer rows: research, move, end_turn (arg-less), train; 0 choose_reward rows.
    kinds_seq = ["research", "move", "end_turn", "train"]
    buf = _make_constructed_buffer(net0, v2_sp, kinds_seq)

    # 1. Exact gradient amplification on boosted kind vs untouched kinds (SGD lr=1.0, no grad clipping).
    cfg_base = PPOConfig(
        size=6,
        ruleset="v2",
        arch="v2",
        num_envs=1,
        num_steps=4,
        num_minibatches=1,
        update_epochs=1,
        ent_coef=0.01,
        max_grad_norm=1e9,
        arg_ent_coef_by_kind={"research": 0.01, "choose_reward": 0.25},
    )
    cfg_boost = PPOConfig(
        size=6,
        ruleset="v2",
        arch="v2",
        num_envs=1,
        num_steps=4,
        num_minibatches=1,
        update_epochs=1,
        ent_coef=0.01,
        max_grad_norm=1e9,
        arg_ent_coef_by_kind={"research": 10.0, "choose_reward": 0.25},
    )

    net_base = copy.deepcopy(net0)
    net_boost = copy.deepcopy(net0)
    m_base = train_update(
        net_base, torch.optim.SGD(net_base.parameters(), lr=1.0), buf, cfg_base, torch.Generator().manual_seed(0)
    )
    m_boost = train_update(
        net_boost, torch.optim.SGD(net_boost.parameters(), lr=1.0), buf, cfg_boost, torch.Generator().manual_seed(0)
    )

    # Exact gradient comparison: research enum head grad matches independent backward of extra bonus;
    # untouched train enum head & move tile_keys gradients are identical.
    grad_base_res_w = net0.arg_head.enum[res_enum_idx].weight - net_base.arg_head.enum[res_enum_idx].weight
    grad_boost_res_w = net0.arg_head.enum[res_enum_idx].weight - net_boost.arg_head.enum[res_enum_idx].weight
    assert grad_boost_res_w.norm().item() > 10.0 * grad_base_res_w.norm().item()

    # Independent check of gradient difference -(10.0 - 0.01) * mean(1[kind==research] * h_arg).
    net_ref = copy.deepcopy(net0)
    ev_ref = net_ref.evaluate(
        buf.board.reshape(4, *buf.board.shape[2:]),
        buf.globals.reshape(4, -1),
        buf.actors.reshape(4),
        buf.kinds.reshape(4),
        buf.args.reshape(4),
        buf.actor_mask.reshape(4, -1),
        buf.kind_mask.reshape(4, -1),
        buf.arg_mask.reshape(4, -1),
    )
    delta_ent_loss = -(10.0 - 0.01) * (ev_ref.head_entropy["arg"][0] / 4.0)
    (expected_diff_w,) = torch.autograd.grad(delta_ent_loss, net_ref.arg_head.enum[res_enum_idx].weight)
    torch.testing.assert_close(grad_boost_res_w - grad_base_res_w, expected_diff_w, atol=1e-5, rtol=1e-5)

    grad_base_train_w = net0.arg_head.enum[train_enum_idx].weight - net_base.arg_head.enum[train_enum_idx].weight
    grad_boost_train_w = net0.arg_head.enum[train_enum_idx].weight - net_boost.arg_head.enum[train_enum_idx].weight
    torch.testing.assert_close(grad_boost_train_w, grad_base_train_w, atol=1e-6, rtol=0.0)

    grad_base_move_k = net0.arg_head.tile_keys[move_tile_idx].weight - net_base.arg_head.tile_keys[move_tile_idx].weight
    grad_boost_move_k = net0.arg_head.tile_keys[move_tile_idx].weight - net_boost.arg_head.tile_keys[move_tile_idx].weight
    torch.testing.assert_close(grad_boost_move_k, grad_base_move_k, atol=1e-6, rtol=0.0)

    # Actor and kind heads must still use base cfg.ent_coef (never weighted by arg_coef_vec[mb_kinds]).
    grad_base_actor = net0.actor_head.tile.weight - net_base.actor_head.tile.weight
    grad_boost_actor = net0.actor_head.tile.weight - net_boost.actor_head.tile.weight
    torch.testing.assert_close(grad_boost_actor, grad_base_actor, atol=1e-6, rtol=0.0)

    grad_base_kind = net0.kind_head.mlp[-1].weight - net_base.kind_head.mlp[-1].weight
    grad_boost_kind = net0.kind_head.mlp[-1].weight - net_boost.kind_head.mlp[-1].weight
    torch.testing.assert_close(grad_boost_kind, grad_base_kind, atol=1e-6, rtol=0.0)

    # Metrics: research logged with exact initial h_arg[0], choose_reward logged as None (0 rows).
    assert m_base["entropy_arg_research"] == pytest.approx(ev_ref.head_entropy["arg"][0].item(), abs=1e-6)
    assert m_base["entropy_arg_choose_reward"] is None
    assert "entropy_arg_train" not in m_base

    # 2. Equal-to-ent_coef override matches default arg_ent_coef_by_kind={} up to float tolerance,
    #    and explicit arg_ent_coefs={} overrides cfg.arg_ent_coef_by_kind.
    cfg_default = PPOConfig(
        size=6, ruleset="v2", arch="v2", num_envs=1, num_steps=4, num_minibatches=1, update_epochs=1, ent_coef=0.01
    )
    cfg_default_with_coef = PPOConfig(
        size=6,
        ruleset="v2",
        arch="v2",
        num_envs=1,
        num_steps=4,
        num_minibatches=1,
        update_epochs=1,
        ent_coef=0.01,
        arg_ent_coef_by_kind={"research": 10.0},
    )
    net_d = copy.deepcopy(net0)
    net_eq = copy.deepcopy(net0)
    net_ov_empty = copy.deepcopy(net0)
    m_d = train_update(
        net_d, torch.optim.Adam(net_d.parameters(), lr=1e-3), buf, cfg_default, torch.Generator().manual_seed(1)
    )
    m_eq = train_update(
        net_eq,
        torch.optim.Adam(net_eq.parameters(), lr=1e-3),
        buf,
        cfg_default,
        torch.Generator().manual_seed(1),
        arg_ent_coefs={"research": 0.01, "move": 0.01, "train": 0.01},
    )
    m_ov_empty = train_update(
        net_ov_empty,
        torch.optim.Adam(net_ov_empty.parameters(), lr=1e-3),
        buf,
        cfg_default_with_coef,
        torch.Generator().manual_seed(1),
        arg_ent_coefs={},
    )
    assert not any(k.startswith("entropy_arg_") for k in m_d)
    assert not any(k.startswith("entropy_arg_") for k in m_ov_empty)
    assert m_ov_empty == pytest.approx(m_d, abs=1e-7)
    assert _same_state(net_ov_empty.state_dict(), net_d.state_dict())

    for k in ("pg_loss", "v_loss", "entropy", "entropy_actor", "entropy_kind", "entropy_arg"):
        assert m_eq[k] == pytest.approx(m_d[k], abs=1e-6)
    for k in net_d.state_dict():
        torch.testing.assert_close(net_eq.state_dict()[k], net_d.state_dict()[k], atol=1e-6, rtol=1e-6)
    assert m_eq["entropy_arg_research"] == pytest.approx(ev_ref.head_entropy["arg"][0].item(), abs=1e-6)
    assert m_eq["entropy_arg_move"] == pytest.approx(ev_ref.head_entropy["arg"][1].item(), abs=1e-6)
    assert m_eq["entropy_arg_train"] == pytest.approx(ev_ref.head_entropy["arg"][3].item(), abs=1e-6)

    # 3. Multi-row weighted mean & target_kl early break (lr=0 so h_arg is exact across minibatches).
    buf2 = _make_constructed_buffer(net0, v2_sp, ["research", "research", "train", "end_turn"])
    with torch.no_grad():
        ev2 = net0.evaluate(
            buf2.board.reshape(4, *buf2.board.shape[2:]),
            buf2.globals.reshape(4, -1),
            buf2.actors.reshape(4),
            buf2.kinds.reshape(4),
            buf2.args.reshape(4),
            buf2.actor_mask.reshape(4, -1),
            buf2.kind_mask.reshape(4, -1),
            buf2.arg_mask.reshape(4, -1),
        )
    cfg_kl = PPOConfig(
        size=6,
        ruleset="v2",
        arch="v2",
        num_envs=1,
        num_steps=4,
        num_minibatches=2,
        update_epochs=3,
        target_kl=-1.0,  # forces early stop after epoch 1
    )
    net_kl = copy.deepcopy(net0)
    m_kl = train_update(
        net_kl,
        torch.optim.SGD(net_kl.parameters(), lr=0.0),
        buf2,
        cfg_kl,
        torch.Generator().manual_seed(2),
        arg_ent_coefs={"research": 0.15, "train": 0.05, "choose_reward": 0.25},
    )
    assert m_kl["entropy_arg_research"] == pytest.approx(ev2.head_entropy["arg"][:2].mean().item(), abs=1e-6)
    assert m_kl["entropy_arg_train"] == pytest.approx(ev2.head_entropy["arg"][2].item(), abs=1e-6)
    assert m_kl["entropy_arg_choose_reward"] is None

    # 4. Validation errors in train_update.
    for bad_coefs in (
        {"nonexistent": 0.1},
        {"research": -0.01},
        {"research": float("nan")},
        {"research": float("inf")},
        {"research": True},
    ):
        with pytest.raises(ValueError):
            train_update(
                net_d,
                torch.optim.SGD(net_d.parameters(), lr=0.0),
                buf,
                cfg_default,
                torch.Generator().manual_seed(0),
                arg_ent_coefs=bad_coefs,
            )

    # v2 kind passed against a v1 buffer raises ValueError.
    v1_sp = _v1_spec(size=6)
    net_v1 = _tiny_net(v1_sp, seed=0, arch="v1", width=16)
    buf_v1 = _make_constructed_buffer(net_v1, v1_sp, ["research", "train"])
    with pytest.raises(ValueError):
        train_update(
            net_v1,
            torch.optim.SGD(net_v1.parameters(), lr=0.0),
            buf_v1,
            PPOConfig(size=6, ruleset="v1", arch="v1", num_envs=1, num_steps=2, num_minibatches=1, update_epochs=1),
            torch.Generator().manual_seed(0),
            arg_ent_coefs={"build_building": 0.1},
        )


# ---------------------------------------------------------------- 4. End-to-End train.run & Exact Resume


def _save_peaked_ckpt(
    path: pathlib.Path, spec: dict, seed: int = 21, *, ruleset: str = "v2", arch: str = "v2"
) -> tuple[PolicyNet, dict]:
    net = _tiny_net(spec, seed=seed, arch=arch, width=16)
    _peak_enum_heads(net, scale=20.0, bias_val=50.0)
    cfg = PPOConfig(size=6, turn_cap=4, ruleset=ruleset, arch=arch, width=16, blocks=1, device="cpu")
    save_checkpoint(
        str(path),
        model=net,
        optimizer=None,
        cfg=cfg,
        global_step=0,
        stage=0,
        seed_index=None,
        rng_state=None,
        spec=spec,
    )
    return net, {k: v.detach().clone() for k, v in net.state_dict().items()}


def test_train_run_reset_enum_heads_step0_and_warm_start(monkeypatch, tmp_path):
    v2_sp = _v2_spec(size=6)
    v1_sp = _v1_spec(size=6)
    init_path = tmp_path / "init_peaked.pt"
    _, init_sd = _save_peaked_ckpt(init_path, v2_sp, seed=21)
    ws_path = tmp_path / "ws_v1_peaked.pt"
    _save_peaked_ckpt(ws_path, v1_sp, seed=25, ruleset="v1", arch="v1")

    res_k = v2_sp["action_types"].index("research")
    rew_k = v2_sp["action_types"].index("choose_reward")
    train_k = v2_sp["action_types"].index("train")
    tmp_net = _tiny_net(v2_sp, seed=0, arch="v2", width=16)
    res_idx = tmp_net.arg_head.enum_kinds.index(res_k)
    rew_idx = tmp_net.arg_head.enum_kinds.index(rew_k)
    train_idx = tmp_net.arg_head.enum_kinds.index(train_k)
    reset_keys = {
        f"arg_head.enum.{res_idx}.weight",
        f"arg_head.enum.{res_idx}.bias",
        f"arg_head.enum.{rew_idx}.weight",
        f"arg_head.enum.{rew_idx}.bias",
    }

    def run_and_capture_step0(
        run_name: str, reset_list: list[str], *, warm_start_path: pathlib.Path | None = None
    ) -> tuple[dict, float, float]:
        captured: dict[str, torch.Tensor] = {}
        orig_collect = train.collect_rollout

        def spy_collect(net, vec, buf, gen, action_filter=None):
            if not captured:
                for k, v in net.state_dict().items():
                    captured[k] = v.detach().clone()
                board, glob, actors = _sample_inputs(v2_sp, batch=4, seed=5)
                with torch.no_grad():
                    feats = net.trunk(board, glob)
                    r_log = net.arg_logits(feats, actors, torch.full_like(actors, res_k))
                    t_log = net.arg_logits(feats, actors, torch.full_like(actors, train_k))
                captured["_res_max"] = r_log[:, : v2_sp["arg_lens"][res_k]].abs().max().item()
                captured["_train_max"] = t_log[:, : v2_sp["arg_lens"][train_k]].abs().max().item()
            return orig_collect(net, vec, buf, gen, action_filter=action_filter)

        cfg = PPOConfig(
            size=6,
            turn_cap=4,
            ruleset="v2",
            arch="v1" if warm_start_path is not None else "v2",
            width=16,
            blocks=1,
            num_envs=4,
            num_steps=16,
            num_minibatches=2,
            update_epochs=1,
            total_steps=64,
            eval_every=64,
            eval_seeds=1,
            selfplay=False,
            discount_mode="turn",
            reset_enum_heads=reset_list,
            warm_start_checkpoint=str(warm_start_path) if warm_start_path is not None else None,
            device="cpu",
            seed=4,
            opponents=["economy"],
            stages=[{"opponents": ["economy"]}],
        )
        with monkeypatch.context() as mp:
            mp.setattr(train, "collect_rollout", spy_collect)
            train.run(
                cfg,
                str(tmp_path / run_name),
                init_checkpoint=None if warm_start_path is not None else str(init_path),
            )
        res_max = captured.pop("_res_max")
        train_max = captured.pop("_train_max")
        return captured, res_max, train_max

    sd_no_reset, res_max_no, train_max_no = run_and_capture_step0("no_reset", [])
    assert _same_state(sd_no_reset, init_sd)
    assert res_max_no > 10.0
    assert train_max_no > 10.0

    sd_reset, res_max_yes, train_max_yes = run_and_capture_step0("reset_init", ["research", "choose_reward"])
    assert res_max_yes < 0.5
    assert train_max_yes == pytest.approx(train_max_no, abs=1e-6)
    for k, v in sd_reset.items():
        if k in reset_keys:
            assert not torch.equal(v, init_sd[k]), k
            if k.endswith(".bias"):
                assert torch.equal(v, torch.zeros_like(v)), k
        else:
            assert torch.equal(v, init_sd[k]), f"{k} must stay bit-for-bit equal to init checkpoint"
    assert torch.equal(sd_reset[f"arg_head.enum.{train_idx}.bias"], init_sd[f"arg_head.enum.{train_idx}.bias"])

    # warm_start_checkpoint (v1 -> v2) also resets selected enum heads while preserving transferred train head.
    sd_ws_no_reset, ws_res_no, ws_train_no = run_and_capture_step0("ws_no_reset", [], warm_start_path=ws_path)
    sd_ws_reset, ws_res_yes, ws_train_yes = run_and_capture_step0(
        "ws_reset", ["research", "choose_reward"], warm_start_path=ws_path
    )
    assert ws_res_no > 10.0 and ws_res_yes < 0.5
    assert ws_train_no > 10.0 and ws_train_yes == pytest.approx(ws_train_no, abs=1e-6)
    for k, v in sd_ws_reset.items():
        if k in reset_keys:
            assert not torch.equal(v, sd_ws_no_reset[k]), k
            if k.endswith(".bias"):
                assert torch.equal(v, torch.zeros_like(v)), k
        else:
            assert torch.equal(v, sd_ws_no_reset[k]), k


def test_train_run_v2_selfplay_entropy_schedule_logging_and_exact_resume(monkeypatch, tmp_path):
    v2_sp = _v2_spec(size=6)
    init_path = tmp_path / "init_peaked.pt"
    _, init_sd = _save_peaked_ckpt(init_path, v2_sp, seed=22)

    anchor_path = tmp_path / "anchor.pt"
    _save_peaked_ckpt(anchor_path, v2_sp, seed=23)

    res_k = v2_sp["action_types"].index("research")
    rew_k = v2_sp["action_types"].index("choose_reward")
    tmp_net = _tiny_net(v2_sp, seed=0, arch="v2", width=16)
    res_idx = tmp_net.arg_head.enum_kinds.index(res_k)
    rew_idx = tmp_net.arg_head.enum_kinds.index(rew_k)
    reset_keys = {
        f"arg_head.enum.{res_idx}.weight",
        f"arg_head.enum.{res_idx}.bias",
        f"arg_head.enum.{rew_idx}.weight",
        f"arg_head.enum.{rew_idx}.bias",
    }

    cfg = PPOConfig(
        size=6,
        turn_cap=4,
        ruleset="v2",
        arch="v2",
        width=16,
        blocks=1,
        num_envs=4,
        num_steps=16,
        num_minibatches=2,
        update_epochs=1,
        total_steps=256,
        eval_every=128,
        eval_seeds=1,
        rating_every=128,
        rating_seeds=1,
        snapshot_every=128,
        snapshot_win_rate=None,
        tournament_seeds=1,
        selfplay=True,
        rollout="stream",
        opponent_forward="auto",
        p_bot=0.25,
        p_self=0.25,
        p_latest=0.25,
        pfsp_mode="hard",
        anchor_checkpoints=[str(anchor_path)],
        shaping_weight=0.0,
        shaping_anneal_steps=None,
        discount_mode="turn",
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        arg_ent_coef_by_kind={"research": 0.15, "train": 0.05, "choose_reward": 0.25},
        arg_ent_anneal_steps=128,  # batch = 64 -> arg_ent_anneal_updates = 2
        reset_enum_heads=["research", "choose_reward"],
        paired_seeds=True,
        device="cpu",
        seed=3,
        opponents=["economy", "rush"],
        stages=[{"opponents": ["economy", "rush"]}],
    )

    seen_coefs: list[dict[str, float] | None] = []
    reset_calls: list[list[str]] = []
    orig_update = train.train_update
    orig_reset = PolicyNet.reset_enum_heads

    def spy_update(net, optimizer, buffer, c, generator, **kw):
        seen_coefs.append(kw.get("arg_ent_coefs"))
        return orig_update(net, optimizer, buffer, c, generator, **kw)

    def spy_reset(self, kind_names, spec):
        reset_calls.append(list(kind_names))
        return orig_reset(self, kind_names, spec)

    run_dir = tmp_path / "run"
    with monkeypatch.context() as mp:
        mp.setattr(train, "train_update", spy_update)
        mp.setattr(PolicyNet, "reset_enum_heads", spy_reset)
        train.run(cfg, str(run_dir), init_checkpoint=str(init_path))

    assert reset_calls == [["research", "choose_reward"]]
    assert (run_dir / "ckpt_final.pt").exists()
    assert (run_dir / "pool" / "snap_0.pt").exists()
    assert (run_dir / "tournament.json").exists()

    # snap_0 captured right after reset_enum_heads and before update 1.
    snap0_sd = load_checkpoint(str(run_dir / "pool" / "snap_0.pt"), spec=v2_sp).model
    for k, v in snap0_sd.items():
        if k in reset_keys:
            assert not torch.equal(v, init_sd[k]), k
            if k.endswith(".bias"):
                assert torch.equal(v, torch.zeros_like(v)), k
        else:
            assert torch.equal(v, init_sd[k]), k

    # Schedule passed to train_update across updates 1..4 (anneal_updates = 128 // 64 = 2).
    assert seen_coefs == [
        {"research": pytest.approx(0.15), "train": pytest.approx(0.05), "choose_reward": pytest.approx(0.25)},
        {"research": pytest.approx(0.08), "train": pytest.approx(0.03), "choose_reward": pytest.approx(0.13)},
        {"research": pytest.approx(0.01), "train": pytest.approx(0.01), "choose_reward": pytest.approx(0.01)},
        {"research": pytest.approx(0.01), "train": pytest.approx(0.01), "choose_reward": pytest.approx(0.01)},
    ]

    orig_m = _jsonl(run_dir / "metrics.jsonl")
    assert [r["update"] for r in orig_m] == [1, 2, 3, 4]
    for row in orig_m:
        for key in ("entropy_arg_research", "entropy_arg_train", "entropy_arg_choose_reward"):
            assert key in row
            assert row[key] is None or (isinstance(row[key], float) and math.isfinite(row[key]) and row[key] >= 0.0)

    # Exact bit-for-bit mid-run --resume from ckpt_128.pt (after update 2):
    # reset_enum_heads must NOT be called again, and arg_ent_schedule resumes at updates 3 and 4.
    seen_coefs.clear()
    reset_calls.clear()
    resumed_dir = tmp_path / "resumed"
    with monkeypatch.context() as mp:
        mp.setattr(train, "train_update", spy_update)
        mp.setattr(PolicyNet, "reset_enum_heads", spy_reset)
        train.run(cfg, str(resumed_dir), resume=str(run_dir / "ckpt_128.pt"))

    assert reset_calls == [], "reset_enum_heads must NEVER be called on --resume"
    assert seen_coefs == [
        {"research": pytest.approx(0.01), "train": pytest.approx(0.01), "choose_reward": pytest.approx(0.01)},
        {"research": pytest.approx(0.01), "train": pytest.approx(0.01), "choose_reward": pytest.approx(0.01)},
    ]
    res_m = _jsonl(resumed_dir / "metrics.jsonl")
    assert [r["update"] for r in res_m] == [3, 4]
    assert [_untimed(r) for r in res_m] == [_untimed(r) for r in orig_m[2:]]
    orig_e = _jsonl(run_dir / "eval.jsonl")
    res_e = _jsonl(resumed_dir / "eval.jsonl")
    assert [_untimed(r) for r in res_e] == [_untimed(r) for r in orig_e if r["global_step"] > 128]
    assert _same_state(
        torch.load(resumed_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"],
        torch.load(run_dir / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"],
    )


def test_m25_default_parity_and_v1_hashes(monkeypatch, tmp_path):
    assert arg_ent_schedule(1, {}, 0.01, None) == {}

    v2_sp = _v2_spec(size=6)
    init_path = tmp_path / "init.pt"
    _save_peaked_ckpt(init_path, v2_sp, seed=31)

    cfg_default = PPOConfig(
        size=6,
        turn_cap=4,
        ruleset="v2",
        arch="v2",
        width=16,
        blocks=1,
        num_envs=4,
        num_steps=16,
        num_minibatches=2,
        update_epochs=1,
        total_steps=128,
        eval_every=128,
        eval_seeds=1,
        selfplay=False,
        discount_mode="turn",
        arg_ent_coef_by_kind={},
        arg_ent_anneal_steps=None,
        reset_enum_heads=[],
        device="cpu",
        seed=7,
        opponents=["economy"],
        stages=[{"opponents": ["economy"]}],
    )

    reset_calls: list = []
    passed_coefs: list = []
    orig_update = train.train_update
    orig_reset = PolicyNet.reset_enum_heads

    def spy_reset(self, kind_names, spec):
        reset_calls.append(list(kind_names))
        return orig_reset(self, kind_names, spec)

    def spy_update(net, optimizer, buffer, c, generator, **kw):
        passed_coefs.append(kw.get("arg_ent_coefs"))
        return orig_update(net, optimizer, buffer, c, generator, **kw)

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    with monkeypatch.context() as mp:
        mp.setattr(PolicyNet, "reset_enum_heads", spy_reset)
        mp.setattr(train, "train_update", spy_update)
        train.run(cfg_default, str(run_a), init_checkpoint=str(init_path))
        train.run(cfg_default, str(run_b), init_checkpoint=str(init_path))

    assert reset_calls == []
    assert passed_coefs == [None, None, None, None]

    m_a = _jsonl(run_a / "metrics.jsonl")
    m_b = _jsonl(run_b / "metrics.jsonl")
    assert [_untimed(r) for r in m_a] == [_untimed(r) for r in m_b]
    for row in m_a:
        assert not any(k.startswith("entropy_arg_") for k in row)
    assert _same_state(
        torch.load(run_a / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"],
        torch.load(run_b / "ckpt_final.pt", map_location="cpu", weights_only=False)["model"],
    )

    # Also verify train_update(..., arg_ent_coefs={}) matches arg_ent_coefs=None bit-for-bit.
    net_a = _tiny_net(v2_sp, seed=31, arch="v2", width=16)
    net_b = copy.deepcopy(net_a)
    buf = _make_constructed_buffer(net_a, v2_sp, ["research", "move", "train", "end_turn"])
    cfg_small = PPOConfig(size=6, ruleset="v2", arch="v2", num_envs=1, num_steps=4, num_minibatches=2, update_epochs=1)
    res_none = train_update(
        net_a, torch.optim.Adam(net_a.parameters(), lr=1e-3), buf, cfg_small, torch.Generator().manual_seed(0)
    )
    res_empty = train_update(
        net_b,
        torch.optim.Adam(net_b.parameters(), lr=1e-3),
        buf,
        cfg_small,
        torch.Generator().manual_seed(0),
        arg_ent_coefs={},
    )
    assert res_empty == res_none
    assert _same_state(net_b.state_dict(), net_a.state_dict())

    # Unchanged v1 rules_hash and obs_hash(11).
    v1_11 = ps.Env(size=11, ruleset="v1").spec()
    assert v1_11["rules_hash"] == "a8b52b91eae34503"
    assert v1_11["obs_hash"] == "d5f9b1033cfd55ca"
