"""ComfyUI entry point for local Caramel-2 speech synthesis."""

from comfy_api.latest import ComfyExtension, IO

from .nodes import Caramel2ModelLoader, Caramel2TextToSpeech


class Caramel2Extension(ComfyExtension):
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [Caramel2ModelLoader, Caramel2TextToSpeech]


async def comfy_entrypoint() -> Caramel2Extension:
    return Caramel2Extension()
