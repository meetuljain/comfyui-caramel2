"""Fetch missing Caramel-2 data files when a workflow loads the model."""

import os
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from comfy import model_management as mm
from comfy.utils import ProgressBar

MODEL_FILES = ("config.json", "tokenizer.json", "model.safetensors",
               "vocoder.safetensors", "voices.safetensors")
SOURCE = "https://huggingface.co/naklecha/caramel-2/resolve/main/"


class _HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        url = urlsplit(newurl)
        host = url.hostname or ""
        if url.scheme != "https" or not (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co"))):
            raise URLError("Unexpected download location")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(destination: Path, progress: ProgressBar, offset: int):
    limit = 64 * 1024**2 if destination.suffix == ".json" else 8 * 1024**3
    size_error = f"{destination.name} exceeds the automatic download limit. Check the file on Hugging Face."
    opener = build_opener(_HubRedirect())
    output = tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False)
    partial = Path(output.name)
    try:
        with output:
            try:
                with opener.open(SOURCE + destination.name, timeout=60) as response:
                    if response.status != 200 or response.headers.get_content_type() == "text/html":
                        raise URLError("Unexpected response")
                    length = response.headers.get("Content-Length", "")
                    total = int(length) if length.isdecimal() else None
                    if total is not None and total > limit:
                        raise RuntimeError(size_error)
                    received = 0
                    while True:
                        mm.throw_exception_if_processing_interrupted()
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        received += len(chunk)
                        if received > limit:
                            raise RuntimeError(size_error)
                        output.write(chunk)
                        if total:
                            progress.update_absolute(offset + min(99, received * 100 // total))
                    if not received or (total is not None and received != total):
                        raise URLError("Incomplete download")
            except (URLError, HTTPException, TimeoutError, ConnectionError) as exc:
                raise RuntimeError(
                    f"Could not download {destination.name} from Hugging Face. Check your connection "
                    f"and retry, or place the file in {destination.parent}."
                ) from exc
        mm.throw_exception_if_processing_interrupted()
        # Publish the complete file without replacing anything another process created.
        if os.name == "nt":
            partial.rename(destination)
        else:
            os.link(partial, destination)
    finally:
        partial.unlink(missing_ok=True)


def ensure_model_files(directory: Path):
    missing = [name for name in MODEL_FILES if not (directory / name).is_file()]
    if not missing:
        return
    if os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "on", "yes", "true"}:
        raise FileNotFoundError(
            f"Offline mode is enabled. Put {', '.join(missing)} in {directory} to use Caramel-2."
        )
    if directory.is_symlink() or directory.resolve() != directory.parent.resolve() / directory.name:
        raise ValueError(f"Choose a local model folder or add the missing files manually in {directory}.")
    progress = ProgressBar(len(missing) * 100)
    progress.update_absolute(0)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for index, name in enumerate(missing):
            mm.throw_exception_if_processing_interrupted()
            destination = directory / name
            if not destination.is_file():
                if os.path.lexists(destination):
                    raise FileExistsError(destination)
                _download(destination, progress, index * 100)
            progress.update_absolute((index + 1) * 100)
    except FileExistsError as exc:
        raise RuntimeError(f"A conflicting file or folder exists in {directory}. Check the model files and retry.") from exc
    except OSError as exc:
        raise RuntimeError(f"Cannot save Caramel-2 in {directory}. Check free space and write access, then retry.") from exc
