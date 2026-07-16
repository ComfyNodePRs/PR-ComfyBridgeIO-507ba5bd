"""BridgeResult — 워크플로우 실행 결과 컨테이너."""

import base64
import io
from typing import Any


class BridgeResult:
    """
    워크플로우 실행 결과를 담는 컨테이너.

    BridgeOutput 노드에 지정한 이름으로 값을 회수할 수 있다.
    """

    def __init__(self, outputs: dict[str, Any]):
        self._outputs = outputs

    def get(self, name: str, default: Any = None) -> Any:
        """이름으로 결과를 반환한다."""
        return self._outputs.get(name, default)

    def keys(self) -> list[str]:
        """사용 가능한 출력 이름 목록을 반환한다."""
        return list(self._outputs.keys())

    def as_pil(self, name: str):
        """IMAGE 타입 결과를 PIL Image로 반환한다."""
        from PIL import Image
        value = self._outputs[name]
        if isinstance(value, bytes):
            return Image.open(io.BytesIO(value))
        if isinstance(value, dict) and value.get("__type__") == "image":
            data = base64.b64decode(value["data"])
            return Image.open(io.BytesIO(data))
        raise TypeError(f"'{name}' is not an image type: {type(value)}")

    def as_bytes(self, name: str) -> bytes:
        """IMAGE 타입 결과를 PNG bytes로 반환한다."""
        value = self._outputs[name]
        if isinstance(value, bytes):
            return value
        if isinstance(value, dict) and value.get("__type__") == "image":
            return base64.b64decode(value["data"])
        raise TypeError(f"'{name}' is not an image type: {type(value)}")

    def __repr__(self) -> str:
        return f"BridgeResult(keys={self.keys()})"
