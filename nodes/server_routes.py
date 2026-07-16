"""
ComfyUI PromptServer에 마운트되는 커스텀 라우트.

GET /comfybridge/results/{prompt_id}
    → BridgeOutput 노드가 저장한 결과를 JSON으로 반환.
    → IMAGE 타입은 base64 PNG 문자열로 직렬화.
    → 스칼라 타입은 JSON 네이티브 값.
"""

import base64
import io
import json
import logging
from collections import OrderedDict

logger = logging.getLogger(__name__)

# 결과 저장소: { prompt_id: { name: value } }
_MAX_ENTRIES = 100
_results_store: OrderedDict[str, dict] = OrderedDict()


def store_bridge_result(prompt_id: str, name: str, value) -> None:
    """BridgeOutput 노드 실행 시 결과를 저장한다."""
    if prompt_id not in _results_store:
        _results_store[prompt_id] = {}
        # LRU: 최대 개수 초과 시 가장 오래된 항목 제거
        if len(_results_store) > _MAX_ENTRIES:
            _results_store.popitem(last=False)
    _results_store[prompt_id][name] = value
    logger.debug(f"[ComfyBridgeIO] stored result: prompt_id={prompt_id}, name={name}")


def _serialize_value(value) -> object:
    """결과 값을 JSON 직렬화 가능한 형태로 변환한다."""
    # torch.Tensor (IMAGE/LATENT 등)
    try:
        import torch
        if isinstance(value, torch.Tensor):
            # IMAGE: [B, H, W, C] float32 → PNG bytes → base64
            if value.dim() == 4:
                from PIL import Image
                import numpy as np
                img_np = (value[0].cpu().numpy() * 255).clip(0, 255).astype("uint8")
                img = Image.fromarray(img_np)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return {"__type__": "image", "data": base64.b64encode(buf.getvalue()).decode()}
            return {"__type__": "tensor", "shape": list(value.shape)}
    except ImportError:
        pass

    # PIL Image
    try:
        from PIL import Image
        if isinstance(value, Image.Image):
            buf = io.BytesIO()
            value.save(buf, format="PNG")
            return {"__type__": "image", "data": base64.b64encode(buf.getvalue()).decode()}
    except ImportError:
        pass

    # JSON 네이티브 타입
    if isinstance(value, (str, int, float, bool, type(None))):
        return value

    # 기타: repr 반환
    return {"__type__": "unsupported", "repr": repr(value)}


def register_routes():
    """PromptServer에 커스텀 라우트를 등록한다."""
    try:
        from aiohttp import web
        from server import PromptServer

        @PromptServer.instance.routes.get("/comfybridge/results/{prompt_id}")
        async def get_bridge_results(request: web.Request) -> web.Response:
            prompt_id = request.match_info["prompt_id"]
            if prompt_id not in _results_store:
                return web.Response(
                    status=404,
                    content_type="application/json",
                    body=json.dumps({"error": f"No results for prompt_id '{prompt_id}'"}),
                )
            outputs = {
                name: _serialize_value(val)
                for name, val in _results_store[prompt_id].items()
            }
            return web.Response(
                content_type="application/json",
                body=json.dumps({"outputs": outputs}),
            )

        logger.info("[ComfyBridgeIO] Registered route: GET /comfybridge/results/{prompt_id}")
    except Exception as e:
        logger.warning(f"[ComfyBridgeIO] Failed to register routes: {e}")
