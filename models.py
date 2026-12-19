"""Local Caramel-2 model discovery and runtime selection."""

import logging
import platform
import sys
from pathlib import Path

import folder_paths
import torch
from comfy import model_management as mm

from .download import MODEL_FILES, ensure_model_files
from .settings import VOICES

DIRECT = "Caramel-2"
DEFAULT_ROOT = Path(folder_paths.models_dir) / "caramel2"
folder_paths.add_model_folder_path("caramel2", str(DEFAULT_ROOT))


def model_directories() -> dict[str, Path]:
    """Use configured search order and keep the first complete copy of each name."""
    found = {}
    partial = {}
    for folder in folder_paths.get_folder_paths("caramel2"):
        root = Path(folder)
        if not root.is_dir():
            continue
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.casefold())
        except OSError as exc:
            logging.getLogger(__name__).warning("Could not read %s. %s", root, exc)
            continue
        for directory in [root, *(p for p in children if not p.name.startswith(".") and p.is_dir())]:
            label = DIRECT if directory == root else f"{DIRECT} / {directory.name}"
            count = sum((directory / name).is_file() for name in MODEL_FILES)
            if count == len(MODEL_FILES):
                found.setdefault(label, directory)
            elif count:
                partial.setdefault(label, directory)
    for label, directory in partial.items():
        found.setdefault(label, directory)
    found.setdefault(DIRECT, DEFAULT_ROOT)
    return found


def model_fingerprint(name):
    # A linked model selector has no value yet when ComfyUI computes cache keys.
    signatures = []
    for label, path in model_directories().items():
        if name is not None and name != label:
            continue
        files = []
        for filename in MODEL_FILES:
            try:
                st = (path / filename).stat()
            except OSError:
                files.append(None)
            else:
                files.append((st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        signatures.append((label, str(path), tuple(files)))
    return tuple(signatures)


def _resolve(name: str) -> Path:
    # Never interpret a workflow's widget string as a filesystem path.
    path = model_directories().get(name)
    if path is None:
        raise ValueError("This model is no longer available. Refresh ComfyUI and choose a model again.")
    return path


def _target(device: str, precision: str):
    if device not in ("auto", "cuda", "mlx", "cpu") or precision not in ("auto", "bf16", "fp32"):
        raise ValueError("Choose a listed device and precision.")
    if device == "cpu":
        target = torch.device("cpu")
    else:
        target = mm.get_torch_device()
    cuda = target.type == "cuda" and mm.is_nvidia() and torch.cuda.is_available()
    apple = sys.platform == "darwin" and platform.machine().lower() == "arm64"
    if device == "auto":
        if cuda:
            device = "cuda"
        elif apple and target.type == "mps":
            device = "mlx"
        else:
            device = "cpu"

    if device == "mlx":
        if not apple:
            raise ValueError("MLX requires an Apple Silicon Mac. Choose auto or CPU.")
        if precision == "fp32":
            raise ValueError("For MLX, choose auto or BF16. For FP32 on a Mac, choose CPU.")
        return None, None
    if device == "cuda":
        if not cuda:
            raise ValueError("ComfyUI has no active NVIDIA CUDA device. Choose auto or CPU.")
        with torch.cuda.device(target):
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        if precision == "bf16" and not native_bf16:
            raise ValueError("This GPU does not support native BF16. Choose auto or FP32.")
        dtype = torch.bfloat16 if native_bf16 and precision != "fp32" else torch.float32
        return target, dtype
    if precision == "bf16":
        raise ValueError("For CPU speech generation, choose auto or FP32.")
    return torch.device("cpu"), torch.float32


def load_model(name, device, precision):
    path = _resolve(name)
    target, dtype = _target(device, precision)
    mm.throw_exception_if_processing_interrupted()
    try:
        if target is None:
            from .mlx_engine import CaramelEngine
        else:
            from .torch_engine import CaramelEngine

        ensure_model_files(path)
        mm.throw_exception_if_processing_interrupted()
        if target is None:
            engine = CaramelEngine(path)
        else:
            if target.type == "cuda":
                # Ask ComfyUI to make room for the transferred weights and inference.
                model_bytes = (path / "model.safetensors").stat().st_size
                other_bytes = sum((path / f).stat().st_size for f in ("voices.safetensors", "vocoder.safetensors"))
                multiplier = 2 if dtype == torch.float32 else 1
                mm.free_memory(multiplier * (model_bytes + other_bytes) + mm.minimum_inference_memory(), target)
            engine = CaramelEngine(path, target, dtype)
    except ImportError as exc:
        raise RuntimeError(
            "Caramel-2 could not load a required library. Install the node's requirements "
            "in ComfyUI's Python environment and restart ComfyUI."
        ) from exc
    if not all(voice in engine.voices for voice in VOICES):
        raise ValueError("Both Caramel-2 voices are required. Download voices.safetensors again.")
    return engine
