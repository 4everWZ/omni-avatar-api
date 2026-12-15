"""Original-precision FLUX.2-klein backend with CPU text encoding and task-scoped GPU/LoRA lifecycle."""

import base64
from io import BytesIO
import math
from time import monotonic

from .base import ImageValidationError, check_cancelled
from .registry import MAX_ADAPTER_SCALE, AdapterRegistry, AdapterSpec

MODEL = 'black-forest-labs/FLUX.2-klein-4B'
REVISION = 'e7b7dc27f91deacad38e78976d1f2b499d76a294'
DEFAULT_SIZE = '1024x1024'
SUPPORTED_SIZES = ('1024x1024', '1344x768', '768x1344', '896x1152', '1152x896')
MAX_ADAPTERS = 2


class Flux2KleinBackend:
    backend_id = 'flux2_klein'
    base_model = MODEL
    revision = REVISION

    def __init__(self, path, num_inference_steps=4, *, adapter_registry=None, adapters_dir=None):
        if not 1 <= num_inference_steps <= 32:
            raise ValueError('Image inference steps must be between 1 and 32')
        self.path = path
        self.num_inference_steps = num_inference_steps
        self.pipe = None
        self.cpu_weights = None
        self.adapter_registry = (adapter_registry if adapter_registry is not None
                                 else AdapterRegistry(adapters_dir, base_model=MODEL))

    @staticmethod
    def free_memory():
        import pynvml as nvml
        nvml.nvmlInit()
        try:
            return nvml.nvmlDeviceGetMemoryInfo(nvml.nvmlDeviceGetHandleByIndex(0)).free
        finally:
            nvml.nvmlShutdown()

    def capabilities(self):
        adapters = [spec.to_dict() for spec in self.adapter_registry.list_adapters()]
        return {
            'backend': self.backend_id,
            'base_model': self.base_model,
            'revision': self.revision,
            'default_size': DEFAULT_SIZE,
            'supported_sizes': list(SUPPORTED_SIZES),
            'supports_reference_image': True,
            'max_adapters': MAX_ADAPTERS,
            'scale_range': {'min_exclusive': 0.0, 'max': MAX_ADAPTER_SCALE},
            'num_inference_steps': self.num_inference_steps,
            'adapters': adapters,
        }

    def validate_request(self, payload: dict) -> tuple[int, int, list[tuple[AdapterSpec, float]]]:
        if not isinstance(payload, dict):
            raise ImageValidationError('invalid_image_request', 'Request payload must be a JSON object')
        prompt = payload.get('prompt')
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096:
            raise ImageValidationError('invalid_image_request', 'prompt must be a non-empty string up to 4096 chars')
        seed = payload.get('seed')
        if type(seed) is not int or not 0 <= seed < 2 ** 32:
            raise ImageValidationError('invalid_image_request', 'seed must be an unsigned 32-bit integer')

        raw_width = payload.get('width')
        raw_height = payload.get('height')
        if raw_width is None and raw_height is None:
            width, height = 1024, 1024
        elif raw_width is None or raw_height is None:
            raise ImageValidationError('invalid_image_request', 'width and height must be provided together')
        elif type(raw_width) is not int or type(raw_height) is not int:
            raise ImageValidationError('invalid_image_request', 'width and height must be integers')
        else:
            width, height = raw_width, raw_height
        if f'{width}x{height}' not in SUPPORTED_SIZES:
            raise ImageValidationError('invalid_image_request', f'Unsupported image size {width}x{height}')

        raw_adapters = payload.get('adapters')
        if raw_adapters is None:
            raw_adapters = []
        if not isinstance(raw_adapters, list):
            raise ImageValidationError('invalid_image_adapter', 'adapters must be a list')
        if len(raw_adapters) > MAX_ADAPTERS:
            raise ImageValidationError('invalid_image_adapter', f'At most {MAX_ADAPTERS} adapters may be used per job')

        has_reference = payload.get('reference_image_base64') is not None
        resolved: list[tuple[AdapterSpec, float]] = []
        seen_ids: set[str] = set()
        for item in raw_adapters:
            if not isinstance(item, dict):
                raise ImageValidationError('invalid_image_adapter', 'Each adapter entry must be an object')
            adapter_id = item.get('id')
            if not isinstance(adapter_id, str) or not adapter_id.strip():
                raise ImageValidationError('invalid_image_adapter', 'Adapter id must be a non-empty string')
            if adapter_id in seen_ids:
                raise ImageValidationError('invalid_image_adapter', f'Duplicate adapter {adapter_id!r}')
            seen_ids.add(adapter_id)

            spec = self.adapter_registry.get(adapter_id)
            if spec is None:
                raise ImageValidationError('invalid_image_adapter', f'Unknown adapter {adapter_id!r}')
            if not spec.compatible:
                raise ImageValidationError(
                    'incompatible_image_adapter',
                    f'Adapter {adapter_id!r} targets {spec.base_model}, incompatible with {self.base_model}',
                )
            if has_reference and not spec.supports_reference_image:
                raise ImageValidationError(
                    'incompatible_image_adapter',
                    f'Adapter {adapter_id!r} does not support reference_image_base64',
                )

            raw_scale = item.get('scale')
            if raw_scale is None:
                scale = spec.default_scale
            else:
                if not isinstance(raw_scale, (int, float)) or type(raw_scale) is bool:
                    raise ImageValidationError('invalid_image_adapter', f'Invalid scale for adapter {adapter_id!r}')
                scale = float(raw_scale)
                if not math.isfinite(scale) or not (0.0 < scale <= MAX_ADAPTER_SCALE):
                    raise ImageValidationError(
                        'invalid_image_adapter',
                        f'Adapter scale for {adapter_id!r} must be in (0.0, {MAX_ADAPTER_SCALE}]',
                    )
            resolved.append((spec, scale))

        return width, height, resolved

    def load_cpu(self):
        if self.pipe is not None:
            return
        import torch
        from diffusers import Flux2KleinPipeline

        class MixedDevicePipeline(Flux2KleinPipeline):
            @property
            def _execution_device(self):
                return self.transformer.device

        torch.set_num_threads(min(torch.get_num_threads(), 6))
        pipe = MixedDevicePipeline.from_pretrained(self.path, torch_dtype=torch.bfloat16,
                                                  local_files_only=True)
        pipe.set_progress_bar_config(disable=True)
        self.cpu_weights = [(module, module.state_dict(), nonpersistent_buffers(module))
                            for module in (pipe.transformer, pipe.vae)]
        self.pipe = pipe

    def encode(self, prompt):
        import torch
        with torch.inference_mode():
            embeddings, _ = self.pipe.encode_prompt(prompt=prompt, device=torch.device('cpu'))
        return embeddings

    def warm_cpu(self):
        self.load_cpu()
        self.encode('warmup')

    def prepare(self, payload, cancelled):
        from PIL import Image, ImageOps

        started = monotonic()
        check_cancelled(cancelled)
        width, height, resolved_adapters = self.validate_request(payload)

        reference = None
        if data := payload.get('reference_image_base64'):
            with Image.open(BytesIO(base64.b64decode(data, validate=True))) as source:
                if source.format not in ('PNG', 'JPEG') or source.width * source.height > 8_000_000:
                    raise ImageValidationError('invalid_image_request',
                                               'Expected a PNG or JPEG of at most eight megapixels')
                reference = ImageOps.exif_transpose(source).convert('RGB')
                # The pipeline scales by pixel area, preserving detail in wide design sheets.
        self.load_cpu()
        loaded = monotonic()
        check_cancelled(cancelled)
        embeddings = self.encode(payload['prompt'])
        check_cancelled(cancelled)
        return (reference, embeddings, payload['seed'], width, height, resolved_adapters,
                {'load_cpu': loaded - started, 'encode_cpu': monotonic() - loaded})

    def generate(self, prepared, cancelled):
        import torch
        reference, embeddings, seed, width, height, resolved_adapters, timing = prepared
        pipe = self.pipe

        def step(pipe, index, timestep, state):
            check_cancelled(cancelled)
            return state

        check_cancelled(cancelled)
        started = monotonic()
        lora_attempted = False
        with torch.inference_mode():
            torch.cuda.reset_peak_memory_stats()
            try:
                pipe.transformer.to('cuda')
                pipe.vae.to('cuda')
                check_cancelled(cancelled)
                if resolved_adapters:
                    lora_attempted = True
                    for spec, _ in resolved_adapters:
                        pipe.load_lora_weights(str(spec.weights_path), adapter_name=spec.id, local_files_only=True)
                        check_cancelled(cancelled)
                    pipe.set_adapters(
                        [spec.id for spec, _ in resolved_adapters],
                        adapter_weights=[scale for _, scale in resolved_adapters],
                    )
                    check_cancelled(cancelled)
                uploaded = monotonic()
                image = pipe(prompt_embeds=embeddings.to('cuda'), image=reference,
                             width=width, height=height, guidance_scale=1.0,
                             num_inference_steps=self.num_inference_steps,
                             generator=torch.Generator(device='cuda').manual_seed(seed),
                             callback_on_step_end=step).images[0]
                torch.cuda.synchronize()
                generated = monotonic()
                peak = torch.cuda.max_memory_reserved()
                check_cancelled(cancelled)
            finally:
                try:
                    if lora_attempted:
                        pipe.unload_lora_weights()
                    for module, weights, buffers in self.cpu_weights:
                        module.load_state_dict(weights, assign=True)
                        for child, name, buffer in buffers:
                            child.register_buffer(name, buffer, persistent=False)
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                except BaseException:
                    # Terminate the CUDA context before a replacement worker can report idle.
                    import os
                    os._exit(1)
        output = BytesIO()
        image.save(output, format='PNG')
        return {
            'png': base64.b64encode(output.getvalue()).decode('ascii'),
            'width': width,
            'height': height,
            'adapters_used': [
                {'id': spec.id, 'scale': scale, 'revision': spec.revision}
                for spec, scale in resolved_adapters
            ],
            'timing': timing | {
                'upload_gpu': uploaded - started,
                'inference': generated - uploaded,
                'cleanup_and_png': monotonic() - generated,
            },
            'worker_peak_reserved_bytes': peak,
        }


def nonpersistent_buffers(module):
    return [(child, name, buffer) for child in module.modules()
            for name, buffer in child.named_buffers(recurse=False)
            if name in child._non_persistent_buffers_set]
