"""Pluggable image worker backends and adapter registry."""

import os
from pathlib import Path

from .base import Cancelled, ImageBackend, ImageValidationError, check_cancelled
from .flux2_klein import (
    DEFAULT_SIZE,
    MAX_ADAPTERS,
    MAX_ADAPTER_SCALE,
    MODEL,
    REVISION,
    SUPPORTED_SIZES,
    Flux2KleinBackend,
    nonpersistent_buffers,
)
from .registry import AdapterRegistry, AdapterSpec

BACKEND_FACTORIES = {
    'flux2_klein': Flux2KleinBackend,
}


def create_backend(backend_name=None, *, model_path=None, num_inference_steps=None, adapters_dir=None):
    name = (backend_name if backend_name is not None
            else os.environ.get('OMNI_IMAGE_BACKEND', 'flux2_klein')).strip() or 'flux2_klein'
    factory = BACKEND_FACTORIES.get(name)
    if factory is None:
        supported = ', '.join(sorted(BACKEND_FACTORIES))
        raise ValueError(f'Unknown OMNI_IMAGE_BACKEND {name!r}; expected one of: {supported}')
    steps = (num_inference_steps if num_inference_steps is not None
             else int(os.environ.get('OMNI_IMAGE_STEPS', '4')))
    path = Path('/models') / REVISION if model_path is None else Path(model_path)
    return factory(path, steps, adapters_dir=adapters_dir)


__all__ = [
    'AdapterRegistry',
    'AdapterSpec',
    'BACKEND_FACTORIES',
    'Cancelled',
    'DEFAULT_SIZE',
    'Flux2KleinBackend',
    'ImageBackend',
    'ImageValidationError',
    'MAX_ADAPTERS',
    'MAX_ADAPTER_SCALE',
    'MODEL',
    'REVISION',
    'SUPPORTED_SIZES',
    'check_cancelled',
    'create_backend',
    'nonpersistent_buffers',
]
