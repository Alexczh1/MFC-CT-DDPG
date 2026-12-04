"""Continuous-time deterministic actor-critic learning for mean field control."""

__version__ = "0.1.0"
ALGORITHM_NAME = "CT-DDPG_MFC"
__all__ = ["ALGORITHM_NAME", "CTDDPG_MFC"]


def __getattr__(name):
    if name == "CTDDPG_MFC":
        from .algorithm import CTDDPG_MFC
        return CTDDPG_MFC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
