from __future__ import annotations


class ProcessTreeError(RuntimeError):
    """A provider could not be started, or its tree could not be held."""


class ContainmentUnavailable(ProcessTreeError):
    """This platform has no process-tree containment here, so the provider is refused, never run uncontained."""
