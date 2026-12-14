"""Algorithm base class and registry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from rsl_rl.env import VecEnv

# -----------------------------------------------------------------------
# Registry
# -----------------------------------------------------------------------

_ALGORITHM_REGISTRY: dict[str, type] = {}


def register_algorithm(name: str):
    """Class decorator that registers an algorithm by name."""

    def decorator(cls: type) -> type:
        _ALGORITHM_REGISTRY[name] = cls
        return cls

    return decorator


def get_algorithm(name: str, **kwargs: Any) -> BaseAlgorithm:
    """Instantiate a registered algorithm by name."""
    if name not in _ALGORITHM_REGISTRY:
        available = ", ".join(sorted(_ALGORITHM_REGISTRY.keys()))
        raise KeyError(f"Unknown algorithm '{name}'. Available: {available}")
    return _ALGORITHM_REGISTRY[name](**kwargs)


def list_algorithms() -> list[str]:
    return sorted(_ALGORITHM_REGISTRY.keys())


class BaseAlgorithm(ABC):
    """Abstract base for RL"""

    @abstractmethod
    def __init__(
        self,
        env: VecEnv,
        config: dict[str, Any],
        log_dir: Path,
        params: dict,
        device_id: int = 0,
    ): ...

    @abstractmethod
    def train(self) -> tuple[Any, Any, Any]:  # placeholder until the rsl_rl types (TO-DO M1.2)
        """Run training.  Returns ``(make_policy, params, metrics)``."""

    @abstractmethod
    def save(self, path: Path, params: Any):
        """Save trained params to disk."""

    @classmethod
    @abstractmethod
    def load(cls, path: Path) -> Any:
        """Load trained params from disk."""

    @abstractmethod
    def exportable_policy(self, path: Path):
        """Not sure what this is supposed to do"""
