# Caramel-2 for ComfyUI

Caramel-2 is a free, open-source text-to-speech model that turns written English into natural-sounding speech. It runs on consumer hardware.

Create dialogue and voiceovers in ComfyUI with **two English voices and six tones** on Windows, Apple Silicon Macs and Linux.

## Installation

Open a terminal in `ComfyUI/custom_nodes` and run

```sh
git clone https://github.com/meetuljain/comfyui-caramel2.git
```

Restart ComfyUI.

## Example workflow

Open **Templates → Custom Nodes → comfyui-caramel2 → Caramel-2 Text to Speech**, or drag the [example workflow](https://github.com/meetuljain/comfyui-caramel2/raw/refs/heads/main/example_workflows/Caramel-2%20Text%20to%20Speech.json) onto the canvas.

The first run automatically downloads the model (about 2.4 GB) to `ComfyUI/models/caramel2`.

## Credits

ComfyUI integration by [Meetul Jain](https://github.com/meetuljain). Based on [Cloudy’s Caramel-2](https://github.com/naklecha/caramel-2) and [sdz-1997’s PyTorch port](https://github.com/naklecha/caramel-2/pull/1).

[Apache 2.0](https://github.com/meetuljain/comfyui-caramel2/blob/main/LICENSE) · [NOTICE](https://github.com/meetuljain/comfyui-caramel2/blob/main/NOTICE)
