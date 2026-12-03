"""Per-game gameplay telemetry and v2->v1 masked counterfactual evaluation.

`python -m polytopia_rl.telemetry --checkpoint CKPT [--opponent self|CKPT|rush|economy|random]
    [--seeds 100] [--sampled] [--counterfactual] [--out DIR]`
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import polytopia_sim
import torch

from polytopia_rl.evaluate import wilson_interval
<<<<<<< HEAD
=======
from polytopia_rl.masking import ActionFilter
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
from polytopia_rl.rating import fit_ratings
from polytopia_rl.selfplay import net_batch_policy
from polytopia_rl.suite import DEFAULT_TURN_CAP
from polytopia_rl.tournament import BOTS, RATING_SEED_BASE, Player, play_pair
from polytopia_rl.vec_env import agent_outcome, env_kwargs_of, env_masks_fn


@dataclass
class CounterfactualResult:
    games: int
    full_wins: int
    v1_only_wins: int
    draws: int
    score: float  # (full_wins + 0.5 * draws) / games
    win_rate: float  # full_wins / games
    wilson_lo: float
    wilson_hi: float
    elo_diff: float  # Bradley-Terry Elo of full_v2 relative to v1_only = 0
    by_seat: dict  # {0: full_v2 win rate as seat 0, 1: as seat 1}


@dataclass
class TelemetryResult:
    checkpoint: str | None
    opponent: str
    ruleset: str
    obs_hash: str
    rules_hash: str
    step: int | None
    greedy: bool
    summary: dict
    actions: dict
    techs: dict
    units: dict
    buildings: dict
    monuments: dict
    site_actions: dict
    rewards: dict
    counterfactual: CounterfactualResult | None = None


def v1_only_batch_policy(
    net,
    v1_spec: dict,
    v2_spec: dict,
    generator: torch.Generator,
    *,
    greedy: bool = True,
    device: str = "cpu",
) -> Callable:
    """Batch policy for a v2 `PolicyNet` that masks out every v2-only `ActionType` and v2-only
    enum argument (`train`, `research`, `site`), leaving only legal v1 actions."""
<<<<<<< HEAD
    k1 = len(v1_spec["action_types"])
    k2 = len(v2_spec["action_types"])
    if list(v2_spec["action_types"][:k1]) != list(v1_spec["action_types"]):
        raise ValueError("v2_spec action_types must extend v1_spec action_types")
    v1_arg_lens = [int(x) for x in v1_spec["arg_lens"]]
    v2_arg_lens = [int(x) for x in v2_spec["arg_lens"]]
    restricted = [k for k in range(k1) if v1_arg_lens[k] < v2_arg_lens[k]]
    num_tiles = v2_spec["height"] * v2_spec["width"]

    def policy(envs: list) -> list[tuple[int, int, int]]:
        obs = [env.observation() for env in envs]
        board = torch.from_numpy(np.stack([b for b, _ in obs])).to(device)
        glob = torch.from_numpy(np.stack([g for _, g in obs])).to(device)
        km_cache: dict[tuple[int, int], np.ndarray] = {}

        def filtered_km(idx: int, actor: int) -> np.ndarray:
            key = (idx, actor)
            cached = km_cache.get(key)
            if cached is not None:
                return cached
            env = envs[idx]
            km = np.zeros(k2, dtype=bool)
            raw = env.kind_mask(actor)
            km[:k1] = raw[:k1]
            for k in restricted:
                if km[k]:
                    am = env.arg_mask(actor, k)
                    if not am[: v1_arg_lens[k]].any():
                        km[k] = False
            km_cache[key] = km
            return km

        def masks_fn(stage: str, actors=None, kinds=None) -> np.ndarray:
            if stage == "actor":
                out = np.zeros((len(envs), v2_spec["num_actors"]), dtype=bool)
                for i, env in enumerate(envs):
                    raw_a = env.actor_mask()
                    for a in np.flatnonzero(raw_a):
                        if filtered_km(i, int(a)).any():
                            out[i, int(a)] = True
                return out
            if stage == "kind":
                return np.stack([filtered_km(i, int(a)) for i, a in enumerate(actors)])
            out = np.zeros((len(envs), num_tiles), dtype=bool)
            for i, env in enumerate(envs):
                k = int(kinds[i])
                xm = env.arg_mask(int(actors[i]), k)
                limit = v1_arg_lens[k] if k < k1 else 0
                take = min(xm.size, limit)
                if take > 0:
                    out[i, :take] = xm[:take]
            return out

        with torch.inference_mode():
            out = net.act(net.trunk(board, glob), masks_fn, generator, greedy=greedy, stats=False)
        return list(zip(out.actors.tolist(), out.kinds.tolist(), out.args.tolist()))

    return policy
=======
    af = ActionFilter.v1_only(v1_spec, v2_spec)
    return net_batch_policy(net, generator, greedy=greedy, device=device, action_filter=af)
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52


def run_counterfactual(
    net,
    env_kwargs: dict,
    *,
    seeds: int = 100,
    greedy: bool = True,
    device: str = "cpu",
    seed_base: int = RATING_SEED_BASE,
<<<<<<< HEAD
=======
    action_filter=None,
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
) -> CounterfactualResult:
    """Side-swapped match of `net` (full v2) against `net` with v2-only actions/args masked off."""
    size = env_kwargs.get("size", 11)
    ruleset = env_kwargs.get("ruleset", "v1")
    if ruleset != "v2":
        raise ValueError("counterfactual v1-masking requires ruleset='v2'")
    v1_spec = polytopia_sim.Env(size=size, ruleset="v1").spec()
    v2_spec = polytopia_sim.Env(size=size, ruleset="v2").spec()
    full = Player(
        "full_v2",
<<<<<<< HEAD
        batch_fn=net_batch_policy(net, torch.Generator(device=device).manual_seed(0), greedy=greedy, device=device),
    )
    masked = Player(
        "v1_only",
        batch_fn=v1_only_batch_policy(
            net, v1_spec, v2_spec, torch.Generator(device=device).manual_seed(1), greedy=greedy, device=device
        ),
    )
=======
        batch_fn=net_batch_policy(
            net, torch.Generator(device=device).manual_seed(0), greedy=greedy, device=device, action_filter=action_filter
        ),
    )
    if action_filter is None:
        v1_batch_fn = v1_only_batch_policy(
            net, v1_spec, v2_spec, torch.Generator(device=device).manual_seed(1), greedy=greedy, device=device
        )
    else:
        v1_af = ActionFilter.v1_only(v1_spec, v2_spec)
        merged_kinds = v1_af.mask_kinds | action_filter.mask_kinds
        merged_args = {
            k: v1_af.mask_args.get(k, frozenset()) | action_filter.mask_args.get(k, frozenset())
            for k in set(v1_af.mask_args) | set(action_filter.mask_args)
            if k not in merged_kinds
        }
        merged_af = ActionFilter(v2_spec, mask_kinds=merged_kinds, mask_args=merged_args)
        v1_batch_fn = net_batch_policy(
            net, torch.Generator(device=device).manual_seed(1), greedy=greedy, device=device, action_filter=merged_af
        )
    masked = Player("v1_only", batch_fn=v1_batch_fn)
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
    if seed_base == RATING_SEED_BASE:
        r = play_pair(full, masked, seeds, env_kwargs)
    else:
        # Support custom seed_base in unit tests without duplicating play_pair logic.
        import polytopia_rl.tournament as tourney

        old = tourney.RATING_SEED_BASE
        tourney.RATING_SEED_BASE = seed_base
        try:
            r = play_pair(full, masked, seeds, env_kwargs)
        finally:
            tourney.RATING_SEED_BASE = old

    a_score = r.a_wins + 0.5 * r.draws
    b_score = r.b_wins + 0.5 * r.draws
    wins_mat = np.array([[0.0, a_score], [b_score, 0.0]])
    games_mat = np.array([[0.0, float(r.games)], [float(r.games), 0.0]])
    elo = float(fit_ratings(wins_mat, games_mat, anchor=1)[0])
    lo, hi = wilson_interval(r.a_wins, r.games)
    by_seat = {}
    for s in (0, 1):
        sub = [g for g in r.per_game if g["a_seat"] == s]
        by_seat[s] = sum(g["winner"] == "a" for g in sub) / len(sub) if sub else 0.0
    return CounterfactualResult(
        games=r.games,
        full_wins=r.a_wins,
        v1_only_wins=r.b_wins,
        draws=r.draws,
        score=a_score / r.games if r.games else 0.0,
        win_rate=r.a_wins / r.games if r.games else 0.0,
        wilson_lo=lo,
        wilson_hi=hi,
        elo_diff=elo,
        by_seat=by_seat,
    )


def _new_player_tracker(spec: dict) -> dict:
    return {
        "actions": 0,
        "kind_counts": [0] * len(spec["action_types"]),
        "opp_steps": {},
        "tech_turn": {},
        "tech_avail": set(),
        "unit_counts": [0] * len(spec["unit_types"]),
        "unit_first_turn": {},
        "site_counts": [0] * len(spec["site_actions"]),
        "reward_counts": [0] * len(spec["rewards"]),
        "building_counts": [0] * len(spec.get("buildings", [])),
        "monument_counts": [0] * len(spec.get("monuments", [])),
        "monument_unlocked": [False] * len(spec.get("monuments", [])),
        "monument_placed": [False] * len(spec.get("monuments", [])),
        "max_lighthouses": 0,
        "max_kills": 0,
        "max_connected": 0,
        "outcome": None,
        "final_turn": 0,
    }


def collect_telemetry(
    net,
    env_kwargs: dict,
    *,
    opponent: str = "self",
    opp_net=None,
    seeds: int = 100,
    greedy: bool = True,
    device: str = "cpu",
    seed_base: int = RATING_SEED_BASE,
    checkpoint: str | None = None,
    step: int | None = None,
<<<<<<< HEAD
=======
    action_filter=None,
    opp_action_filter=None,
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
) -> TelemetryResult:
    """Play batched games and aggregate per-game tech, unit, building, road, monument, and
    opportunity telemetry for `net`."""
    kwargs = {k: v for k, v in env_kwargs.items() if k not in ("opponent", "opponent_epsilon", "agent_seat")}
    size = kwargs.get("size", 11)
    ruleset = kwargs.get("ruleset", "v1")
    turn_cap = kwargs.get("turn_cap", DEFAULT_TURN_CAP)
    spec = polytopia_sim.Env(size=size, ruleset=ruleset).spec()
    v1_spec = polytopia_sim.Env(size=size, ruleset="v1").spec()

    action_names = list(spec["action_types"])
    tech_names = list(spec["techs"])
    unit_names = list(spec["unit_types"])
    site_names = list(spec["site_actions"])
    reward_names = list(spec["rewards"])
    building_names = list(spec.get("buildings", []))
    monument_names = list(spec.get("monuments", []))
    v1_tech_set = set(v1_spec["techs"])
    v1_unit_set = set(v1_spec["unit_types"])
    v1_site_set = set(v1_spec["site_actions"])

    ch_idx = {name: i for i, name in enumerate(spec["channel_names"])}
    gl_idx = {name: i for i, name in enumerate(spec["global_names"])}
    kind_idx = {name: i for i, name in enumerate(action_names)}
    num_tiles = spec["height"] * spec["width"]
    global_actor = 3 * num_tiles
    research_k = kind_idx["research"]
    train_k = kind_idx["train"]
    site_k = kind_idx["site"]
    reward_k = kind_idx["choose_reward"]
    bldg_k = kind_idx.get("build_building")
    mon_k = kind_idx.get("build_monument")

    opp_channels = {
        k: ch_idx[ch]
        for k, ch in (
            ("build_road", "can_build_road"),
            ("build_building", "can_build_building"),
            ("build_monument", "can_build_monument"),
            ("destroy", "can_destroy"),
        )
        if ch in ch_idx
    }
    lh_idx = gl_idx.get("my_lighthouses")
    kills_idx = gl_idx.get("my_kills")
    conn_idx = ch_idx.get("city.connected")
    mon_unlock_idx = [gl_idx[f"monument_unlocked.{m}"] for m in monument_names]
    mon_placed_idx = [gl_idx[f"monument_placed.{m}"] for m in monument_names]

    mirror = opponent == "self" and opp_net is None
    bot_opp = opponent in BOTS and opp_net is None
    if not mirror and not bot_opp and opp_net is None:
        raise ValueError(f"unknown opponent {opponent!r} (expected 'self', a bot in {BOTS}, or opp_net)")

    envs = []
    tracked_seats: list[set[int]] = []
    if mirror:
        for j in range(seeds):
            env = polytopia_sim.Env(**kwargs, opponent="none")
            env.reset(seed_base + j)
            envs.append(env)
            tracked_seats.append({0, 1})
    else:
        for j in range(seeds):
            for seat in (0, 1):
                if bot_opp:
                    env = polytopia_sim.Env(**kwargs, opponent=opponent, opponent_epsilon=0.0, agent_seat=seat)
                else:
                    env = polytopia_sim.Env(**kwargs, opponent="none")
                env.reset(seed_base + j)
                envs.append(env)
                tracked_seats.append({seat})

    trackers: dict[tuple[int, int], dict] = {
        (g, s): _new_player_tracker(spec) for g, seats in enumerate(tracked_seats) for s in sorted(seats)
    }

    gen = torch.Generator(device=device).manual_seed(0)
    opp_policy = (
<<<<<<< HEAD
        net_batch_policy(opp_net, torch.Generator(device=device).manual_seed(1), greedy=greedy, device=device)
=======
        net_batch_policy(
            opp_net,
            torch.Generator(device=device).manual_seed(1),
            greedy=greedy,
            device=device,
            action_filter=opp_action_filter,
        )
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
        if opp_net is not None
        else None
    )

    def observe_state(tr: dict, env, board: np.ndarray, glob: np.ndarray) -> None:
        if lh_idx is not None:
            tr["max_lighthouses"] = max(tr["max_lighthouses"], int(round(float(glob[lh_idx]) * 4.0)))
        if kills_idx is not None:
            tr["max_kills"] = max(tr["max_kills"], int(round(float(glob[kills_idx]) * 10.0)))
        if conn_idx is not None:
            tr["max_connected"] = max(tr["max_connected"], int((board[conn_idx] > 0.5).sum()))
        for m_i, gi in enumerate(mon_unlock_idx):
            if glob[gi] > 0.5:
                tr["monument_unlocked"][m_i] = True
        for m_i, gi in enumerate(mon_placed_idx):
            if glob[gi] > 0.5:
                tr["monument_placed"][m_i] = True
        for k_name, ci in opp_channels.items():
            if (board[ci] > 0.5).any():
                tr["opp_steps"][k_name] = tr["opp_steps"].get(k_name, 0) + 1
        if env.actor_mask()[global_actor] and env.kind_mask(global_actor)[research_k]:
            rm = env.arg_mask(global_actor, research_k)
            for t_i in np.flatnonzero(rm):
                tr["tech_avail"].add(int(t_i))

    def record_action(tr: dict, kind: int, arg: int, turn: int) -> None:
        tr["actions"] += 1
        tr["kind_counts"][kind] += 1
        if kind == research_k:
            tr["tech_turn"].setdefault(arg, turn)
        elif kind == train_k:
            tr["unit_counts"][arg] += 1
            tr["unit_first_turn"].setdefault(arg, turn)
        elif kind == site_k:
            tr["site_counts"][arg] += 1
        elif kind == reward_k:
            tr["reward_counts"][arg] += 1
        elif bldg_k is not None and kind == bldg_k:
            tr["building_counts"][arg] += 1
        elif mon_k is not None and kind == mon_k:
            tr["monument_counts"][arg] += 1
            tr["monument_placed"][arg] = True

    live = list(range(len(envs)))
    while live:
        done: set[int] = set()
        net_idx = [g for g in live if envs[g].current_player() in tracked_seats[g]]
        if net_idx:
            sub_envs = [envs[g] for g in net_idx]
            obs_list = [env.observation() for env in sub_envs]
            boards = np.stack([b for b, _ in obs_list])
            globs = np.stack([gl for _, gl in obs_list])
            cur_seats = [env.current_player() for env in sub_envs]
            cur_turns = [env.info()["turn"] for env in sub_envs]
            for pos, g in enumerate(net_idx):
                observe_state(trackers[(g, cur_seats[pos])], sub_envs[pos], obs_list[pos][0], obs_list[pos][1])
            board_t = torch.from_numpy(boards).to(device)
            glob_t = torch.from_numpy(globs).to(device)
<<<<<<< HEAD
            masks_fn = env_masks_fn(sub_envs, num_tiles)
=======
            masks_fn = env_masks_fn(sub_envs, num_tiles) if action_filter is None else action_filter.wrap_masks_fn(sub_envs, num_tiles)
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
            with torch.inference_mode():
                out = net.act(net.trunk(board_t, glob_t), masks_fn, gen, greedy=greedy, stats=False)
            actions = list(zip(out.actors.tolist(), out.kinds.tolist(), out.args.tolist()))
            for pos, (g, (a, k, x)) in enumerate(zip(net_idx, actions)):
                record_action(trackers[(g, cur_seats[pos])], k, x, cur_turns[pos])
                _, _, terminated, truncated = envs[g].step_factored(a, k, x)
                if terminated or truncated:
                    done.add(g)
        if opp_policy is not None:
            opp_idx = [g for g in live if g not in done and envs[g].current_player() not in tracked_seats[g]]
            if opp_idx:
                for g, (a, k, x) in zip(opp_idx, opp_policy([envs[g] for g in opp_idx])):
                    _, _, terminated, truncated = envs[g].step_factored(int(a), int(k), int(x))
                    if terminated or truncated:
                        done.add(g)
        live = [g for g in live if g not in done]

    for g, env in enumerate(envs):
        info = env.info()
        obs_seat = info["observer"]
        if (g, obs_seat) in trackers:
            final_b, final_g = env.observation()
            tr = trackers[(g, obs_seat)]
            if lh_idx is not None:
                tr["max_lighthouses"] = max(tr["max_lighthouses"], int(round(float(final_g[lh_idx]) * 4.0)))
            if kills_idx is not None:
                tr["max_kills"] = max(tr["max_kills"], int(round(float(final_g[kills_idx]) * 10.0)))
            if conn_idx is not None:
                tr["max_connected"] = max(tr["max_connected"], int((final_b[conn_idx] > 0.5).sum()))
            for m_i, gi in enumerate(mon_unlock_idx):
                if final_g[gi] > 0.5:
                    tr["monument_unlocked"][m_i] = True
            for m_i, gi in enumerate(mon_placed_idx):
                if final_g[gi] > 0.5:
                    tr["monument_placed"][m_i] = True
        for s in tracked_seats[g]:
            tr = trackers[(g, s)]
            tr["outcome"] = agent_outcome(info["outcome"], s)
            tr["final_turn"] = int(info["turn"])

    all_tr = list(trackers.values())
    n_pg = len(all_tr)
    n_games = len(envs)
    wins = sum(tr["outcome"] == "win" for tr in all_tr)
    losses = sum(tr["outcome"] == "loss" for tr in all_tr)
    draws = sum(tr["outcome"] == "draw" for tr in all_tr)
    game_turns = [int(env.info()["turn"]) for env in envs]
    total_actions = sum(tr["actions"] for tr in all_tr)
    score_map = {"win": 1.0, "draw": 0.5, "loss": 0.0}

    summary = {
        "games": n_games,
        "player_games": n_pg,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / n_pg if n_pg else 0.0,
        "mean_final_turn": float(np.mean(game_turns)) if game_turns else 0.0,
        "median_final_turn": float(np.median(game_turns)) if game_turns else 0.0,
        "p90_final_turn": float(np.percentile(game_turns, 90)) if game_turns else 0.0,
        "share_score_decided": sum(t >= turn_cap for t in game_turns) / n_games if n_games else 0.0,
        "mean_actions_per_player": total_actions / n_pg if n_pg else 0.0,
        "mean_lighthouses": float(np.mean([tr["max_lighthouses"] for tr in all_tr])) if n_pg else 0.0,
        "mean_max_connected_cities": float(np.mean([tr["max_connected"] for tr in all_tr])) if n_pg else 0.0,
        "mean_kills_capped": float(np.mean([tr["max_kills"] for tr in all_tr])) if n_pg else 0.0,
    }

    actions_out = {}
    for i, name in enumerate(action_names):
        cnt = sum(tr["kind_counts"][i] for tr in all_tr)
        g_cnt = sum(tr["kind_counts"][i] > 0 for tr in all_tr)
        entry = {
            "per_game": cnt / n_pg if n_pg else 0.0,
            "game_rate": g_cnt / n_pg if n_pg else 0.0,
            "action_share": cnt / total_actions if total_actions else 0.0,
        }
        if name in opp_channels:
            opp_g = sum(tr["opp_steps"].get(name, 0) > 0 for tr in all_tr)
            opp_s = sum(tr["opp_steps"].get(name, 0) for tr in all_tr)
            entry["opp_game_rate"] = opp_g / n_pg if n_pg else 0.0
            entry["opp_steps_per_game"] = opp_s / n_pg if n_pg else 0.0
        actions_out[name] = entry

    techs_out = {}
    for i, name in enumerate(tech_names):
        res_tr = [tr for tr in all_tr if i in tr["tech_turn"]]
        not_tr = [tr for tr in all_tr if i not in tr["tech_turn"]]
        avail = sum(i in tr["tech_avail"] for tr in all_tr)
        techs_out[name] = {
            "ruleset": "v1" if name in v1_tech_set else "v2",
            "game_rate": len(res_tr) / n_pg if n_pg else 0.0,
            "avail_game_rate": avail / n_pg if n_pg else 0.0,
            "mean_turn": float(np.mean([tr["tech_turn"][i] for tr in res_tr])) if res_tr else None,
            "score_when_researched": float(np.mean([score_map[tr["outcome"]] for tr in res_tr])) if res_tr else None,
            "score_when_not": float(np.mean([score_map[tr["outcome"]] for tr in not_tr])) if not_tr else None,
        }

    units_out = {}
    for i, name in enumerate(unit_names):
        cnt = sum(tr["unit_counts"][i] for tr in all_tr)
        with_u = [tr for tr in all_tr if tr["unit_counts"][i] > 0]
        units_out[name] = {
            "ruleset": "v1" if name in v1_unit_set else "v2",
            "per_game": cnt / n_pg if n_pg else 0.0,
            "game_rate": len(with_u) / n_pg if n_pg else 0.0,
            "mean_first_turn": float(np.mean([tr["unit_first_turn"][i] for tr in with_u])) if with_u else None,
        }

    buildings_out = {
        name: {
            "per_game": sum(tr["building_counts"][i] for tr in all_tr) / n_pg if n_pg else 0.0,
            "game_rate": sum(tr["building_counts"][i] > 0 for tr in all_tr) / n_pg if n_pg else 0.0,
        }
        for i, name in enumerate(building_names)
    }

    monuments_out = {}
    for i, name in enumerate(monument_names):
        unlocked = sum(tr["monument_unlocked"][i] for tr in all_tr)
        built = sum(tr["monument_counts"][i] > 0 for tr in all_tr)
        monuments_out[name] = {
            "unlocked_game_rate": unlocked / n_pg if n_pg else 0.0,
            "built_game_rate": built / n_pg if n_pg else 0.0,
            "placement_given_unlock": built / unlocked if unlocked else None,
        }

    site_out = {
        name: {
            "ruleset": "v1" if name in v1_site_set else "v2",
            "per_game": sum(tr["site_counts"][i] for tr in all_tr) / n_pg if n_pg else 0.0,
            "game_rate": sum(tr["site_counts"][i] > 0 for tr in all_tr) / n_pg if n_pg else 0.0,
        }
        for i, name in enumerate(site_names)
    }

    rewards_out = {
        name: {
            "per_game": sum(tr["reward_counts"][i] for tr in all_tr) / n_pg if n_pg else 0.0,
            "game_rate": sum(tr["reward_counts"][i] > 0 for tr in all_tr) / n_pg if n_pg else 0.0,
        }
        for i, name in enumerate(reward_names)
    }

    return TelemetryResult(
        checkpoint=checkpoint,
        opponent=opponent,
        ruleset=ruleset,
        obs_hash=spec["obs_hash"],
        rules_hash=spec["rules_hash"],
        step=step,
        greedy=greedy,
        summary=summary,
        actions=actions_out,
        techs=techs_out,
        units=units_out,
        buildings=buildings_out,
        monuments=monuments_out,
        site_actions=site_out,
        rewards=rewards_out,
    )


def _fmt_opt(x: float | None, fmt: str = ".2f") -> str:
    return "-" if x is None else format(x, fmt)


def telemetry_markdown(res: TelemetryResult) -> str:
    s = res.summary
    lines = [
        f"# Telemetry ({res.ruleset}, step {res.step}, opponent `{res.opponent}`, {'greedy' if res.greedy else 'sampled'})",
        "",
        f"obs_hash `{res.obs_hash}`, rules_hash `{res.rules_hash}`",
        "",
        f"- **Games:** {s['games']} ({s['player_games']} player-games), W-L-D {s['wins']}-{s['losses']}-{s['draws']} (win rate {s['win_rate']:.3f})",
        f"- **Final turn:** mean {s['mean_final_turn']:.1f}, median {s['median_final_turn']:.1f}, p90 {s['p90_final_turn']:.1f}; score-decided {s['share_score_decided']:.1%}",
        f"- **Actions/player:** {s['mean_actions_per_player']:.1f}; **lighthouses:** {s['mean_lighthouses']:.2f}/4; **max connected cities:** {s['mean_max_connected_cities']:.2f}",
        "",
        "## Techs",
        "",
        "| tech | ver | researched % | available % | mean turn | score w/ | score w/o |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, d in res.techs.items():
        lines.append(
            f"| {name} | {d['ruleset']} | {d['game_rate']:.1%} | {d['avail_game_rate']:.1%} | "
            f"{_fmt_opt(d['mean_turn'], '.1f')} | {_fmt_opt(d['score_when_researched'], '.3f')} | {_fmt_opt(d['score_when_not'], '.3f')} |"
        )

    lines += [
        "",
        "## Units Trained",
        "",
        "| unit | ver | per game | game % | first turn |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, d in res.units.items():
        lines.append(
            f"| {name} | {d['ruleset']} | {d['per_game']:.2f} | {d['game_rate']:.1%} | {_fmt_opt(d['mean_first_turn'], '.1f')} |"
        )

    lines += [
        "",
        "## Action Types",
        "",
        "| action | per game | game % | share | opp game % | opp steps/g |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, d in res.actions.items():
        opp_g = f"{d['opp_game_rate']:.1%}" if "opp_game_rate" in d else "-"
        opp_s = f"{d['opp_steps_per_game']:.1f}" if "opp_steps_per_game" in d else "-"
        lines.append(f"| {name} | {d['per_game']:.2f} | {d['game_rate']:.1%} | {d['action_share']:.2%} | {opp_g} | {opp_s} |")

    if res.buildings or res.monuments:
        lines += [
            "",
            "## v2 Buildings & Monuments",
            "",
            "| building | per game | game % |",
            "| --- | --- | --- |",
        ]
        for name, d in res.buildings.items():
            lines.append(f"| {name} | {d['per_game']:.2f} | {d['game_rate']:.1%} |")
        lines += [
            "",
            "| monument | unlocked % | built % | placed / unlocked |",
            "| --- | --- | --- | --- |",
        ]
        for name, d in res.monuments.items():
            lines.append(
                f"| {name} | {d['unlocked_game_rate']:.1%} | {d['built_game_rate']:.1%} | {_fmt_opt(d['placement_given_unlock'], '.1%')} |"
            )

    lines += [
        "",
        "## Site Actions",
        "",
        "| site action | ver | per game | game % |",
        "| --- | --- | --- | --- |",
    ]
    for name, d in res.site_actions.items():
        lines.append(f"| {name} | {d['ruleset']} | {d['per_game']:.2f} | {d['game_rate']:.1%} |")

<<<<<<< HEAD
=======
    lines += [
        "",
        "## City Rewards",
        "",
        "| reward | per game | game % |",
        "| --- | --- | --- |",
    ]
    for name, d in res.rewards.items():
        lines.append(f"| {name} | {d['per_game']:.2f} | {d['game_rate']:.1%} |")

>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
    if res.counterfactual is not None:
        cf = res.counterfactual
        lines += [
            "",
            "## Counterfactual: Full v2 vs v1-Only Masked",
            "",
            "| match | games | W-L-D | score | win rate | 95% CI | Elo diff | seat 0 / seat 1 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
            f"| full_v2 vs v1_only | {cf.games} | {cf.full_wins}-{cf.v1_only_wins}-{cf.draws} | {cf.score:.3f} | "
            f"{cf.win_rate:.3f} | [{cf.wilson_lo:.3f}, {cf.wilson_hi:.3f}] | {cf.elo_diff:+.1f} | "
            f"{cf.by_seat[0]:.3f} / {cf.by_seat[1]:.3f} |",
        ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    from polytopia_rl.checkpoint import describe, load_net
    from polytopia_rl.train import resolve_device

    p = argparse.ArgumentParser(description="Per-game v2 gameplay telemetry and v1-masked counterfactual eval.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--opponent", default="self", help="'self' (mirror), bot name, or opponent checkpoint path")
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--sampled", action="store_true", help="sample actions instead of greedy argmax")
    p.add_argument("--counterfactual", action="store_true", help="also run full_v2 vs v1-only masked head-to-head")
    p.add_argument("--out", help="directory to write telemetry.json and telemetry.md")
    p.add_argument("--allow-obs-mismatch", action="store_true")
    a = p.parse_args(argv)

    device = resolve_device("auto")
    net, ck = load_net(a.checkpoint, device, strict_obs=not a.allow_obs_mismatch)
    print(describe(a.checkpoint, ck), flush=True)
<<<<<<< HEAD
    opp_net = None
    opp_label = a.opponent
    if a.opponent not in ("self", *BOTS):
        opp_net, opp_ck = load_net(a.opponent, device, strict_obs=not a.allow_obs_mismatch)
=======
    af = ActionFilter.from_config(ck.cfg, ck.spec)
    opp_net = None
    opp_af = None
    opp_label = a.opponent
    if a.opponent not in ("self", *BOTS):
        opp_net, opp_ck = load_net(a.opponent, device, strict_obs=not a.allow_obs_mismatch)
        opp_af = ActionFilter.from_config(opp_ck.cfg, opp_ck.spec)
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52
        print(f"opponent {describe(a.opponent, opp_ck)}", flush=True)

    env_kw = env_kwargs_of(ck.cfg)
    greedy = not a.sampled
    res = collect_telemetry(
        net,
        env_kw,
        opponent=opp_label,
        opp_net=opp_net,
        seeds=a.seeds,
        greedy=greedy,
        device=device,
        checkpoint=a.checkpoint,
        step=ck.global_step,
<<<<<<< HEAD
    )
    if a.counterfactual:
        res.counterfactual = run_counterfactual(net, env_kw, seeds=a.seeds, greedy=greedy, device=device)
=======
        action_filter=af,
        opp_action_filter=opp_af,
    )
    if a.counterfactual:
        res.counterfactual = run_counterfactual(
            net, env_kw, seeds=a.seeds, greedy=greedy, device=device, action_filter=af
        )
>>>>>>> 89fd5806f5eecd157d0082f6c8550de67448da52

    md = telemetry_markdown(res)
    print(md, end="")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "telemetry.json"), "w") as f:
            json.dump(dataclasses.asdict(res), f, indent=2)
        with open(os.path.join(a.out, "telemetry.md"), "w") as f:
            f.write(md)


if __name__ == "__main__":
    main()
