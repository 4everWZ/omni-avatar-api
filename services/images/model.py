"""Backward-compatible re-export for the default FLUX.2-klein image backend."""

from .backends import (
    MODEL,
    REVISION,
    Cancelled,
    Flux2KleinBackend,
    check_cancelled,
    nonpersistent_buffers,
)

Klein = Flux2KleinBackend

__all__ = [
    'MODEL',
    'REVISION',
    'Cancelled',
    'Flux2KleinBackend',
    'Klein',
    'check_cancelled',
    'nonpersistent_buffers',
]
