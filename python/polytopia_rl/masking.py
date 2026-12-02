"""Factored 3-stage action masking for specialist exploiters and counterfactual eval (docs/MILESTONE_24)."""

from __future__ import annotations

from collections.abc import Callable, Collection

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
        raise NotImplementedError

    @property
    def is_noop(self) -> bool:
        raise NotImplementedError

    @classmethod
    def from_config(cls, cfg, spec: dict) -> ActionFilter | None:
        raise NotImplementedError

    @classmethod
    def v1_only(cls, v1_spec: dict, v2_spec: dict) -> ActionFilter:
        raise NotImplementedError

    def wrap_masks_fn(self, envs: list, num_tiles: int) -> Callable:
        raise NotImplementedError

    def filter_single(self, env) -> Callable:
        raise NotImplementedError

    def wrap_vec_env(self, vec_env) -> Callable:
        raise NotImplementedError
