"""Provider processes, each inside a Windows Job Object that owns its whole tree. Refused on every other platform."""

from .errors import ContainmentUnavailable, ProcessTreeError
from .provider import ProcessTree, ProviderProcess, StopVerdict, launch

__all__ = [
    "ContainmentUnavailable",
    "ProcessTree",
    "ProcessTreeError",
    "ProviderProcess",
    "StopVerdict",
    "launch",
]
