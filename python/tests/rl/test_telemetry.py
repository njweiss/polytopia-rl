"""Tests for `polytopia_rl.telemetry` (per-game v2 telemetry & v1-only masked counterfactual)."""

from __future__ import annotations

import json

import polytopia_sim as ps
import pytest
import torch

from polytopia_rl import telemetry
from polytopia_rl.checkpoint import save_checkpoint
from polytopia_rl.config import PPOConfig
from polytopia_rl.model import PolicyNet


def _tiny_v2_net(seed: int = 0, arch: str = "v2") -> tuple[PolicyNet, dict, PPOConfig]:
    torch.manual_seed(seed)
    cfg = PPOConfig(size=6, turn_cap=4, ruleset="v2", arch=arch, width=8, blocks=1, device="cpu")
    spec = ps.Env(size=6, ruleset="v2").spec()
    net = PolicyNet(spec, width=8, blocks=1, arch=arch)
    return net, spec, cfg


def test_v1_only_batch_policy_never_emits_v2_actions_or_args():
    net, v2_spec, _ = _tiny_v2_net(seed=7)
    v1_spec = ps.Env(size=6, ruleset="v1").spec()
    k1 = len(v1_spec["action_types"])
    v1_arg_lens = list(v1_spec["arg_lens"])
    policy = telemetry.v1_only_batch_policy(net, v1_spec, v2_spec, torch.Generator().manual_seed(0), greedy=False)

    # Play 4 full v2 games with the v1-only masked policy on both seats.
    envs = []
    for s in range(4):
        e = ps.Env(size=6, turn_cap=5, ruleset="v2", opponent="none")
        e.reset(100 + s)
        envs.append(e)

    steps = 0
    live = list(range(len(envs)))
    while live:
        acts = policy([envs[i] for i in live])
        nxt = []
        for i, (a, k, x) in zip(live, acts):
            assert 0 <= k < k1, f"emitted v2-only action type {k}"
            if v1_arg_lens[k] > 0:
                assert 0 <= x < v1_arg_lens[k], f"emitted v2-only arg {x} for kind {k}"
            else:
                assert x == 0
            _, _, term, trunc = envs[i].step_factored(a, k, x)
            steps += 1
            if not (term or trunc):
                nxt.append(i)
        live = nxt
    assert steps > 20


def test_collect_telemetry_mirror_bot_and_checkpoint_opponent():
    net, v2_spec, _ = _tiny_v2_net(seed=1)
    opp_net, _, _ = _tiny_v2_net(seed=2, arch="v1")
    kw = dict(size=6, turn_cap=4, full_observability=False, ruleset="v2")

    # Mirror mode ("self"): 3 games -> 6 player-games.
    res_self = telemetry.collect_telemetry(net, kw, opponent="self", seeds=3, greedy=True, seed_base=50)
    assert res_self.summary["games"] == 3
    assert res_self.summary["player_games"] == 6
    assert res_self.summary["wins"] + res_self.summary["losses"] + res_self.summary["draws"] == 6
    assert res_self.summary["wins"] == res_self.summary["losses"]
    assert res_self.obs_hash == v2_spec["obs_hash"]
    assert res_self.rules_hash == v2_spec["rules_hash"]
    assert set(res_self.techs) == set(v2_spec["techs"])
    assert res_self.techs["roads"]["ruleset"] == "v2"
    assert res_self.techs["riding"]["ruleset"] == "v1"
    assert set(res_self.units) == set(v2_spec["unit_types"])
    assert res_self.units["knight"]["ruleset"] == "v2"
    assert set(res_self.buildings) == set(v2_spec["buildings"])
    assert set(res_self.monuments) == set(v2_spec["monuments"])
    assert "burn_forest" in res_self.site_actions and res_self.site_actions["burn_forest"]["ruleset"] == "v2"
    assert "opp_game_rate" in res_self.actions["build_road"]
    assert "opp_game_rate" in res_self.actions["build_monument"]
    assert sum(d["action_share"] for d in res_self.actions.values()) == pytest.approx(1.0, abs=1e-9)

    # Bot mode ("rush"): 2 seeds x 2 seats = 4 games / 4 player-games.
    res_bot = telemetry.collect_telemetry(net, kw, opponent="rush", seeds=2, greedy=True, seed_base=60)
    assert res_bot.summary["games"] == 4
    assert res_bot.summary["player_games"] == 4

    # Checkpoint vs cross-arch checkpoint: 2 seeds x 2 seats = 4 games / 4 player-games.
    res_opp = telemetry.collect_telemetry(net, kw, opponent="opp.pt", opp_net=opp_net, seeds=2, greedy=True, seed_base=70)
    assert res_opp.summary["games"] == 4
    assert res_opp.summary["player_games"] == 4


def test_run_counterfactual_and_cli_outputs(tmp_path):
    net, v2_spec, cfg = _tiny_v2_net(seed=3)
    ckpt = tmp_path / "model.pt"
    save_checkpoint(
        str(ckpt),
        model=net,
        optimizer=None,
        cfg=cfg,
        global_step=1234,
        stage=0,
        seed_index=None,
        rng_state=None,
        spec=v2_spec,
    )

    out_dir = tmp_path / "out"
    telemetry.main(["--checkpoint", str(ckpt), "--opponent", "self", "--seeds", "2", "--counterfactual", "--out", str(out_dir)])
    data = json.loads((out_dir / "telemetry.json").read_text())
    md = (out_dir / "telemetry.md").read_text()

    assert data["step"] == 1234
    assert data["counterfactual"]["games"] == 4
    assert data["counterfactual"]["full_wins"] + data["counterfactual"]["v1_only_wins"] + data["counterfactual"]["draws"] == 4
    assert "Counterfactual: Full v2 vs v1-Only Masked" in md
    assert "| roads | v2 |" in md
    assert "| knight | v2 |" in md

    # Counterfactual rejects v1 ruleset cleanly.
    with pytest.raises(ValueError, match="ruleset='v2'"):
        telemetry.run_counterfactual(net, dict(size=6, turn_cap=4, ruleset="v1"), seeds=1)


def test_v1_only_batch_policy_drops_v2_only_actors_and_restricted_kinds():
    """An actor whose only legal kind is v2-only (BuildRoad) and a global actor whose Research mask
    contains only v2-only techs must both be cleanly filtered out so only EndTurn remains."""
    import numpy as np

    net, v2_spec, _ = _tiny_v2_net(seed=5)
    v1_spec = ps.Env(size=6, ruleset="v1").spec()
    n_tiles = v2_spec["height"] * v2_spec["width"]
    global_actor = 3 * n_tiles
    site_actor = 2 * n_tiles + 7  # empty field tile with only BuildRoad legal
    research_k = v2_spec["action_types"].index("research")
    end_turn_k = v2_spec["action_types"].index("end_turn")
    build_road_k = v2_spec["action_types"].index("build_road")
    roads_tech = v2_spec["techs"].index("roads")

    class _OnlyV2Env:
        def observation(self):
            return (
                np.zeros((v2_spec["channels"], v2_spec["height"], v2_spec["width"]), dtype=np.float32),
                np.zeros((v2_spec["globals"],), dtype=np.float32),
            )

        def actor_mask(self):
            m = np.zeros(v2_spec["num_actors"], dtype=bool)
            m[site_actor] = True
            m[global_actor] = True
            return m

        def kind_mask(self, actor):
            m = np.zeros(len(v2_spec["action_types"]), dtype=bool)
            if actor == site_actor:
                m[build_road_k] = True
            elif actor == global_actor:
                m[research_k] = True
                m[end_turn_k] = True
            return m

        def arg_mask(self, actor, kind):
            if actor == global_actor and kind == research_k:
                m = np.zeros(len(v2_spec["techs"]), dtype=bool)
                m[roads_tech] = True  # only a v2 tech is affordable
                return m
            return np.zeros(0, dtype=bool)

    policy = telemetry.v1_only_batch_policy(net, v1_spec, v2_spec, torch.Generator().manual_seed(0), greedy=True)
    acts = policy([_OnlyV2Env()])
    assert acts == [(global_actor, end_turn_k, 0)]
