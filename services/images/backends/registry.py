"""Adapter manifest validation, path-traversal protection, and SHA-256 registry."""

from dataclasses import dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any

ADAPTER_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$')
SIZE_RE = re.compile(r'^[1-9]\d{1,4}x[1-9]\d{1,4}$')
MAX_ADAPTER_SCALE = 1.5
HASH_CHUNK_BYTES = 1024 * 1024

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AdapterSpec:
    id: str
    base_model: str
    weights_file: str
    weights_path: Path
    revision: str
    default_scale: float
    supports_reference_image: bool
    trigger_words: tuple[str, ...]
    recommended_sizes: tuple[str, ...]
    notes: str
    compatible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            'id': self.id,
            'base_model': self.base_model,
            'weights_file': self.weights_file,
            'revision': self.revision,
            'default_scale': self.default_scale,
            'supports_reference_image': self.supports_reference_image,
            'trigger_words': list(self.trigger_words),
            'recommended_sizes': list(self.recommended_sizes),
            'notes': self.notes,
            'compatible': self.compatible,
        }


def _validate_str_list(value: Any, field: str, *, pattern: re.Pattern[str] | None = None) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f'{field} must be a list of strings')
    items: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'{field} entries must be non-empty strings')
        if pattern is not None and not pattern.fullmatch(item):
            raise ValueError(f'{field} entry {item!r} has invalid format')
        items.append(item)
    return tuple(items)


class AdapterRegistry:
    def __init__(self, adapters_dir: str | Path | None = None, *, base_model: str | None = None):
        if adapters_dir is None:
            raw = os.environ.get('OMNI_IMAGE_ADAPTERS_DIR', '').strip()
            adapters_dir = raw or None
        self.adapters_dir = Path(adapters_dir) if adapters_dir else None
        self.base_model = base_model
        self._hash_cache: dict[Path, tuple[int, int, str]] = {}
        self._adapters: dict[str, AdapterSpec] = {}
        self.errors: dict[str, str] = {}

    def _hash_file(self, path: Path) -> str:
        stat = path.stat()
        cached = self._hash_cache.get(path)
        if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            while chunk := handle.read(HASH_CHUNK_BYTES):
                digest.update(chunk)
        hex_digest = digest.hexdigest()
        self._hash_cache[path] = (stat.st_mtime_ns, stat.st_size, hex_digest)
        return hex_digest

    def validate_adapter_dir(self, adapter_dir: Path, *, root_resolved: Path | None = None) -> AdapterSpec:
        name = adapter_dir.name
        if not ADAPTER_ID_RE.fullmatch(name):
            raise ValueError(f'Invalid adapter directory name {name!r}')
        dir_resolved = adapter_dir.resolve(strict=True)
        if not dir_resolved.is_dir():
            raise ValueError(f'Adapter path {name!r} is not a directory')
        if root_resolved is not None and not dir_resolved.is_relative_to(root_resolved):
            raise ValueError(f'Adapter directory {name!r} escapes adapters root')

        meta_path = adapter_dir / 'adapter.json'
        meta_resolved = meta_path.resolve(strict=True)
        if not meta_resolved.is_relative_to(dir_resolved) or not meta_resolved.is_file():
            raise ValueError(f'Invalid adapter.json path for {name!r}')

        raw = json.loads(meta_resolved.read_text(encoding='utf-8'))
        if not isinstance(raw, dict):
            raise ValueError('adapter.json must contain a JSON object')

        adapter_id = raw.get('id')
        if not isinstance(adapter_id, str) or not ADAPTER_ID_RE.fullmatch(adapter_id) or adapter_id != name:
            raise ValueError(f'adapter.json id {adapter_id!r} must match directory name {name!r}')

        base_model = raw.get('base_model')
        if not isinstance(base_model, str) or not base_model.strip():
            raise ValueError('adapter.json base_model must be a non-empty string')

        weights_file = raw.get('weights_file')
        if (not isinstance(weights_file, str) or not weights_file.strip()
                or '\x00' in weights_file or weights_file.startswith(('/', '\\'))):
            raise ValueError('adapter.json weights_file must be a relative path')
        weights_rel = Path(weights_file)
        if weights_rel.is_absolute() or '..' in weights_rel.parts:
            raise ValueError(f'Path traversal rejected in weights_file {weights_file!r}')
        weights_resolved = (dir_resolved / weights_rel).resolve(strict=True)
        if (not weights_resolved.is_relative_to(dir_resolved)
                or not weights_resolved.is_file()
                or weights_resolved.suffix != '.safetensors'):
            raise ValueError(f'weights_file {weights_file!r} must resolve to a .safetensors file inside {name!r}')

        if 'default_scale' in raw:
            raw_scale = raw['default_scale']
            if not isinstance(raw_scale, (int, float)) or type(raw_scale) is bool:
                raise ValueError('default_scale must be a number')
            default_scale = float(raw_scale)
            if not math.isfinite(default_scale) or not (0.0 < default_scale <= MAX_ADAPTER_SCALE):
                raise ValueError(f'default_scale must be in (0.0, {MAX_ADAPTER_SCALE}]')
        else:
            default_scale = 1.0

        if 'supports_reference_image' in raw:
            supports_ref = raw['supports_reference_image']
            if type(supports_ref) is not bool:
                raise ValueError('supports_reference_image must be a boolean')
        else:
            supports_ref = True

        trigger_words = (_validate_str_list(raw['trigger_words'], 'trigger_words')
                         if 'trigger_words' in raw else ())
        recommended_sizes = (_validate_str_list(raw['recommended_sizes'], 'recommended_sizes', pattern=SIZE_RE)
                             if 'recommended_sizes' in raw else ())

        if 'notes' in raw:
            notes = raw['notes']
            if not isinstance(notes, str):
                raise ValueError('notes must be a string')
        else:
            notes = ''

        revision = self._hash_file(weights_resolved)
        compatible = self.base_model is None or base_model == self.base_model
        return AdapterSpec(
            id=adapter_id,
            base_model=base_model,
            weights_file=weights_file,
            weights_path=weights_resolved,
            revision=revision,
            default_scale=default_scale,
            supports_reference_image=supports_ref,
            trigger_words=trigger_words,
            recommended_sizes=recommended_sizes,
            notes=notes,
            compatible=compatible,
        )

    def scan(self) -> list[AdapterSpec]:
        self._adapters = {}
        self.errors = {}
        if self.adapters_dir is None or not self.adapters_dir.is_dir():
            return []
        root_resolved = self.adapters_dir.resolve(strict=True)
        for entry in sorted(self.adapters_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith('.') or not entry.is_dir():
                continue
            try:
                spec = self.validate_adapter_dir(entry, root_resolved=root_resolved)
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                logger.warning('Skipping invalid image adapter %s: %s', entry.name, exc)
                self.errors[entry.name] = str(exc)
                continue
            self._adapters[spec.id] = spec
        return list(self._adapters.values())

    def list_adapters(self) -> list[AdapterSpec]:
        return self.scan()

    def get(self, adapter_id: str) -> AdapterSpec | None:
        self.scan()
        return self._adapters.get(adapter_id)
