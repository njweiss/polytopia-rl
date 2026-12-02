"""Factored 3-stage action masking for specialist exploiters and counterfactual eval (docs/MILESTONE_24)."""

from __future__ import annotations

from collections.abc import Callable, Collection

import numpy as np

REWARD_PAIRS: tuple[tuple[str, str], ...] = (
    ("workshop", "explorer"),
    ("city_wall", "resources"),
    ("population_growth", "border_growth"),
    ("park", "super_unit"),
)


class ActionFilter:
    """Filters legal `(actor, kind, arg)` paths across all three factored policy stages."""

    def __init__(
        self,
        spec: dict,
        *,
        mask_kinds: Collection[int] = (),
        mask_args: dict[int, Collection[int]] | None = None,
    ):
        self.num_actors = int(spec["num_actors"])
        self.num_kinds = len(spec["action_types"])
        self.num_tiles = int(spec["height"]) * int(spec["width"])
        self.mask_kinds: frozenset[int] = frozenset(int(k) for k in mask_kinds)
        cleaned: dict[int, frozenset[int]] = {}
        for k, args in (mask_args or {}).items():
            k_int = int(k)
            if k_int in self.mask_kinds:
                continue
            arg_set = frozenset(int(a) for a in args)
            if arg_set:
                cleaned[k_int] = arg_set
        self.mask_args: dict[int, frozenset[int]] = cleaned

    @property
    def is_noop(self) -> bool:
        return not self.mask_kinds and not self.mask_args

    @classmethod
    def from_config(cls, cfg, spec: dict) -> ActionFilter | None:
        mask_train_units = list(getattr(cfg, "mask_train_units", ()) or ())
        mask_rewards = list(getattr(cfg, "mask_rewards", ()) or ())
        if not mask_train_units and not mask_rewards:
            return None
        mask_args: dict[int, list[int]] = {}
        if mask_train_units:
            train_k = spec["action_types"].index("train")
            unit_types = spec["unit_types"]
            mask_args[train_k] = [unit_types.index(name) for name in mask_train_units]
        if mask_rewards:
            reward_k = spec["action_types"].index("choose_reward")
            rewards = spec["rewards"]
            mask_args[reward_k] = [rewards.index(name) for name in mask_rewards]
        return cls(spec, mask_args=mask_args)

    @classmethod
    def v1_only(cls, v1_spec: dict, v2_spec: dict) -> ActionFilter:
        k1 = len(v1_spec["action_types"])
        k2 = len(v2_spec["action_types"])
        if list(v2_spec["action_types"][:k1]) != list(v1_spec["action_types"]):
            raise ValueError("v2_spec action_types must extend v1_spec action_types")
        v1_arg_lens = [int(x) for x in v1_spec["arg_lens"]]
        v2_arg_lens = [int(x) for x in v2_spec["arg_lens"]]
        mask_kinds = range(k1, k2)
        mask_args = {k: range(v1_arg_lens[k], v2_arg_lens[k]) for k in range(k1) if v1_arg_lens[k] < v2_arg_lens[k]}
        return cls(v2_spec, mask_kinds=mask_kinds, mask_args=mask_args)

    @staticmethod
    def _has_allowed_arg(xm: np.ndarray, masked: frozenset[int]) -> bool:
        for idx in np.flatnonzero(xm):
            if int(idx) not in masked:
                return True
        return False

    def wrap_masks_fn(self, envs: list, num_tiles: int) -> Callable:
        km_cache: dict[tuple[int, int], np.ndarray] = {}

        def filtered_km(idx: int, actor: int) -> np.ndarray:
            key = (idx, actor)
            cached = km_cache.get(key)
            if cached is not None:
                return cached
            env = envs[idx]
            km = np.array(env.kind_mask(actor), dtype=bool, copy=True)
            for k in self.mask_kinds:
                if 0 <= k < km.size:
                    km[k] = False
            for k, masked_args in self.mask_args.items():
                if 0 <= k < km.size and km[k]:
                    if not self._has_allowed_arg(env.arg_mask(actor, k), masked_args):
                        km[k] = False
            km_cache[key] = km
            return km

        def masks_fn(stage: str, actors=None, kinds=None) -> np.ndarray:
            if stage == "actor":
                km_cache.clear()
                out = np.zeros((len(envs), self.num_actors), dtype=bool)
                for i, env in enumerate(envs):
                    for a in np.flatnonzero(env.actor_mask()):
                        if filtered_km(i, int(a)).any():
                            out[i, int(a)] = True
                return out
            if stage == "kind":
                if not envs:
                    return np.zeros((0, self.num_kinds), dtype=bool)
                return np.stack([filtered_km(i, int(a)) for i, a in enumerate(actors)])
            if stage == "arg":
                out = np.zeros((len(envs), num_tiles), dtype=bool)
                for i, env in enumerate(envs):
                    k = int(kinds[i])
                    if k in self.mask_kinds:
                        continue
                    xm = env.arg_mask(int(actors[i]), k)
                    take = min(xm.size, num_tiles)
                    if take > 0:
                        out[i, :take] = xm[:take]
                        masked = self.mask_args.get(k)
                        if masked:
                            for idx in masked:
                                if 0 <= idx < take:
                                    out[i, idx] = False
                return out
            raise ValueError(f"unknown mask stage {stage!r}")

        return masks_fn

    def filter_single(self, env) -> Callable:
        return self.wrap_masks_fn([env], self.num_tiles)

    def wrap_vec_env(self, vec_env) -> Callable:
        return self.wrap_masks_fn(vec_env.envs, vec_env.num_tiles)
