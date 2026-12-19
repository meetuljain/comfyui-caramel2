# Caramel-2 for ComfyUI

ComfyUI integration by [Meetul Jain](https://github.com/meetuljain).

Generate English speech locally with [Cloudy's Caramel-2](https://github.com/naklecha/caramel-2). One model loader can feed several speech nodes. The speech node returns a complete 48 kHz mono clip, ready for Preview Audio, Save Audio or another node with an AUDIO input.

## Try the example workflow

After [installing the nodes](#install-the-nodes), restart ComfyUI. Open **Templates → Custom Nodes → comfyui-caramel2 → Caramel-2 Text to Speech**, or download [Caramel-2 Text to Speech.json](example_workflows/Caramel-2%20Text%20to%20Speech.json) and drag the file onto the canvas.

Replace the text in **Caramel-2 Text to Speech** and select **Run**. Listen in **Preview Audio**. The example uses **Best of 1** for a faster first take. The first run downloads about 2.4 GB if the model files are missing.

## Install the nodes

Use a ComfyUI version with the V3 custom node API and PyTorch 2.6 or newer. Keep the PyTorch build supplied by ComfyUI. Run this command from your active ComfyUI installation's `custom_nodes` folder.

```sh
git clone https://github.com/meetuljain/comfyui-caramel2.git
```

For a manual installation, extract the repository to `custom_nodes/comfyui-caramel2` with `__init__.py` directly inside that folder.

Install the packages listed in `requirements.txt` using **the Python environment that runs ComfyUI**. Choose the command matching your installation.

**Windows with a virtual environment** — from the ComfyUI folder in PowerShell

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\custom_nodes\comfyui-caramel2\requirements.txt
```

If the environment uses uv and has no pip, run this instead.

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r .\custom_nodes\comfyui-caramel2\requirements.txt
```

**Windows portable** — from the portable folder containing `python_embeded` and `ComfyUI`

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\comfyui-caramel2\requirements.txt
```

**Apple Silicon Mac** — from the ComfyUI folder with its native arm64 virtual environment active

```sh
python -m pip install -r custom_nodes/comfyui-caramel2/requirements.txt
```

MLX is installed only on native Apple Silicon macOS. On Windows, GPU generation needs a CUDA-enabled ComfyUI installation using an NVIDIA GPU. CPU generation is available with PyTorch and takes longer.

## First run

Queue a workflow that uses **Caramel-2 Model Loader**. The loader downloads any missing files from [naklecha/caramel-2 on Hugging Face](https://huggingface.co/naklecha/caramel-2/tree/main) into the selected folder. A complete download takes about 2.4 GB. Windows and Mac use the same files.

The loader fetches the current version of each missing file from the main branch. It keeps existing files without checking for updates. If a transfer stops, queue the workflow again to retry the missing files. Once all five files are present, generation runs offline.

## Manual or offline setup

To skip the download, place these five files in the model folder before running a workflow. Set `HF_HUB_OFFLINE=1` before starting ComfyUI to prevent downloads even if a file is missing.

```text
ComfyUI/
  models/
    caramel2/
      config.json
      tokenizer.json
      model.safetensors
      vocoder.safetensors
      voices.safetensors
```

If the Hugging Face CLI is installed, this command fetches those files from the ComfyUI folder.

```sh
hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors --local-dir models/caramel2
```

For multiple compatible copies, place each set of five files in its own immediate subfolder under `models/caramel2`. Extra search folders are supported through the `caramel2` key in ComfyUI's `extra_model_paths.yaml`. If two folders contain the same model name, the first complete set in search order wins.

Restart ComfyUI after installing the nodes. Refresh the model list after adding more models.

## Generate speech

1. Add **Caramel-2 Model Loader** and **Caramel-2 Text to Speech** from **audio → Caramel-2**.
2. Connect the loader's **model** output to the speech node's **model** input. Leave **Device** and **Precision** on **auto** for a workflow you can move between Windows and Mac.
3. Type one to three sentences, choose a voice and tone, then connect **audio** to **Preview Audio** or **Save Audio**.
4. Queue the workflow. Use Save Audio to keep a file. The speech node passes audio directly to ComfyUI without writing a WAV file.

| Control | Effect |
| --- | --- |
| Device | Auto follows ComfyUI's active device. It selects CUDA on NVIDIA, MLX on Apple Silicon with MPS active and CPU otherwise. |
| Precision | Auto uses native BF16 on supported CUDA hardware and MLX. CPU and other NVIDIA GPUs use FP32. Choose CPU for FP32 on a Mac. |
| Voice | Choose the female or male English voice. |
| Tone | Normal, thinking, happy, excited, serious or shout. |
| Seed | Start at 697. Change it to request another reading. The same seed can sound different across devices. |
| Steps | Start at 16. Each additional step increases generation time. The range is 2 to 64. |
| Best of | Generate 1 to 4 takes in parallel and keep the highest-scoring one. The default is 4. Choose 1 to reduce memory use and generation time. |

Write numbers as words. Add `<p:200>`, `<p:500>` or `<p:900>` for a short, medium or long pause. The timing is approximate. Newlines are treated as spaces. For longer scripts, use separate speech nodes and join their clips.

## Local operation

After setup, synthesis runs offline. If FFmpeg with libopus is available, the node uses it for the original model's optional Opus processing. Otherwise the node continues with filtering, loudness adjustment and peak limiting.

The model stays on the selected device while ComfyUI caches the loader output. Reuse the same loader across speech nodes. If memory is limited, choose **Best of 1**, split long passages, or use the CPU. Output is a single clip per request. Live playback during generation and voice cloning are outside this node's scope.

## Credits and licence

This project is an independent ComfyUI integration. [Cloudy Softwares Inc.](https://cloudy.so) developed Caramel-2 by distilling OpenBMB's VoxCPM2. This package includes adapted inference code distributed under [Apache 2.0](LICENSE). Retain the [NOTICE](NOTICE) and Cloudy attribution when redistributing. Model files are distributed separately.

- The MLX backend, tokenizer, take scoring and mastering derive from [Cloudy's original implementation at f44268e](https://github.com/naklecha/caramel-2/blob/f44268ee688ffb1d857c65905e0e35a5e5dd30f8/caramel.py).
- The PyTorch backend derives from [sdz-1997's CUDA port at de2043a](https://github.com/sdz-1997/caramel-2/blob/de2043aad9fbc93d0c012a2b9e1671dc5b5264f7/caramel_torch.py), submitted in [pull request 1](https://github.com/naklecha/caramel-2/pull/1).

The ComfyUI adaptation adds local model discovery, optional model downloads, per-loader device selection, interruption handling, shared speech processing and in-memory audio output.
