"""Native ComfyUI nodes for Caramel-2."""

import numpy as np
import torch
from comfy import model_management as mm
from comfy_api.latest import IO

from .models import load_model, model_directories, model_fingerprint
from .settings import SAMPLE_RATE, STYLES, VOICES

CaramelModel = IO.Custom("CARAMEL2_MODEL")
CATEGORY = "audio/Caramel-2"


class Caramel2ModelLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Caramel2ModelLoader",
            display_name="Caramel-2 Model Loader",
            category=CATEGORY,
            description="Load Caramel-2 locally. The first run downloads missing files from Hugging Face.",
            inputs=[
                IO.Combo.Input("model_name", display_name="Model", options=list(model_directories()),
                               tooltip="A full download takes about 2.4 GB. Existing files are reused."),
                IO.Combo.Input("device", display_name="Device", options=["auto", "cuda", "mlx", "cpu"],
                               default="auto", tooltip="Auto uses NVIDIA CUDA, Apple Silicon MLX or CPU."),
                IO.Combo.Input("precision", display_name="Precision", options=["auto", "bf16", "fp32"],
                               default="auto", tooltip="Auto uses BF16 where supported and FP32 on CPU."),
            ],
            outputs=[CaramelModel.Output("model")],
        )

    @classmethod
    def fingerprint_inputs(cls, model_name, device, precision):
        return model_fingerprint(model_name)

    @classmethod
    def execute(cls, model_name, device, precision):
        try:
            return IO.NodeOutput(load_model(model_name, device, precision))
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError("Free GPU memory or choose CPU with auto precision and try again.") from exc


class Caramel2TextToSpeech(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Caramel2TextToSpeech",
            display_name="Caramel-2 Text to Speech",
            category=CATEGORY,
            description="Generate 48 kHz mono speech from English text.",
            inputs=[
                CaramelModel.Input("model"),
                IO.String.Input("text", display_name="Text", multiline=True, default="", dynamic_prompts=False,
                                placeholder="Enter one to three sentences in English.",
                                tooltip="Add <p:200>, <p:500> or <p:900> to suggest a pause."),
                IO.Combo.Input("voice", display_name="Voice", options=list(VOICES), default=VOICES[0]),
                IO.Combo.Input("tone", display_name="Tone", options=list(STYLES), default="normal"),
                IO.Int.Input("seed", display_name="Seed", default=697, min=0, max=4294967295,
                             control_after_generate=True, tooltip="Change the seed for another reading."),
                IO.Int.Input("steps", display_name="Steps", default=16, min=2, max=64,
                             tooltip="More steps increase generation time."),
                IO.Int.Input("best_of", display_name="Best of", default=4, min=1, max=4,
                             tooltip="Keep the highest-scoring take. Choose 1 to use less time and memory."),
            ],
            outputs=[IO.Audio.Output("audio")],
        )

    @classmethod
    def execute(cls, model, text, voice, tone, seed, steps, best_of):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter the text you want to hear.")
        if voice not in VOICES or tone not in STYLES:
            raise ValueError("Choose a listed Caramel-2 voice and tone.")
        if not 0 <= seed <= 4294967295 or not 2 <= steps <= 64 or not 1 <= best_of <= 4:
            raise ValueError("Use a seed from 0 to 4294967295, 2 to 64 steps and 1 to 4 takes.")
        mm.throw_exception_if_processing_interrupted()
        try:
            audio = model.generate(text.strip(), voice, seed, steps, tone, best_of)
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "There is not enough GPU memory for this passage. Set Best of to 1 or shorten the text."
            ) from exc
        mm.throw_exception_if_processing_interrupted()
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("Speech generation failed. Try a shorter passage or a different seed.")
        waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).reshape(1, 1, -1)
        return IO.NodeOutput({"waveform": waveform, "sample_rate": SAMPLE_RATE})
