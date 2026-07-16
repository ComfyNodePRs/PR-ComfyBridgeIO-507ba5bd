"""ComfyBridgeSync — asyncio가 없는 환경을 위한 동기 래퍼."""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .bridge import ComfyBridge
from .result import BridgeResult


class ComfyBridgeSync:
    """
    ComfyBridge의 동기 래퍼.

    사용 예시::

        bridge = ComfyBridgeSync(host="localhost", port=8188)
        result = bridge.run("workflow_api.json", inputs={"prompt": "a cat"})
        image = result.as_pil("output_image")
        image.show()
    """

    def __init__(self, host: str = "localhost", port: int = 8188, timeout: float = 300.0):
        self._bridge = ComfyBridge(host=host, port=port, timeout=timeout)

    def run(
        self,
        workflow: str | dict | Path,
        inputs: dict[str, Any] | None = None,
        progress_callback: Callable[[float], None] | None = None,
    ) -> BridgeResult:
        return asyncio.run(self._bridge.run(workflow, inputs, progress_callback))

    def upload_image(self, image: bytes | str | Path, filename: str = "input.png") -> str:
        return asyncio.run(self._bridge.upload_image(image, filename))
