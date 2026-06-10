"""Standalone scaled-CNN Sparse Competitive Modules reproduction."""

__all__ = ["GaussianModuleLayout", "SCMLinear", "ScaledCNNSCM"]


def __getattr__(name):
    if name in __all__:
        from .model import GaussianModuleLayout, SCMLinear, ScaledCNNSCM

        exports = {
            "GaussianModuleLayout": GaussianModuleLayout,
            "SCMLinear": SCMLinear,
            "ScaledCNNSCM": ScaledCNNSCM,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
