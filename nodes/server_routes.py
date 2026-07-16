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
    """
    결과 값을 JSON 직렬화 가능한 형태로 변환한다.

    타입별 직렬화 전략:
    - IMAGE (torch.Tensor [B,H,W,C]): base64 PNG
    - LATENT (dict{"samples": Tensor}): base64 PNG preview + shape 메타
    - CONDITIONING (list of [Tensor, dict]): 각 조건부 텐서 shape 메타 반환
    - MODEL/CLIP/VAE: 클래스명 + 메타정보 반환 (가중치는 직렬화 불가)
    - 스칼라: 그대로 반환
    - PIL Image: base64 PNG
    """
    # ── torch.Tensor 처리 ───────────────────────────────────────
    try:
        import torch
        import numpy as np
        from PIL import Image

        if isinstance(value, torch.Tensor):
            t = value
            if t.dim() == 4:
                # IMAGE 포맷: [B, H, W, C] float32
                img_np = (t[0].cpu().float().numpy() * 255).clip(0, 255).astype("uint8")
                img = Image.fromarray(img_np)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return {
                    "__type__": "image",
                    "data": base64.b64encode(buf.getvalue()).decode(),
                    "shape": list(t.shape),
                }
            elif t.dim() == 3:
                # [H, W, C] 형태
                img_np = (t.cpu().float().numpy() * 255).clip(0, 255).astype("uint8")
                img = Image.fromarray(img_np)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return {
                    "__type__": "image",
                    "data": base64.b64encode(buf.getvalue()).decode(),
                    "shape": list(t.shape),
                }
            else:
                return {"__type__": "tensor", "shape": list(t.shape), "dtype": str(t.dtype)}

    except ImportError:
        pass

    # ── LATENT dict 처리 ────────────────────────────────────────
    # ComfyUI LATENT 포맷: {"samples": Tensor [B,C,H,W]}
    if isinstance(value, dict) and "samples" in value:
        try:
            import torch
            samples = value["samples"]
            if isinstance(samples, torch.Tensor):
                shape = list(samples.shape)
                # 잠재 공간 디코딩 없이 shape + 간략 통계만 반환
                return {
                    "__type__": "latent",
                    "shape": shape,
                    "batch_size": shape[0] if shape else 0,
                    "channels": shape[1] if len(shape) > 1 else 0,
                    "height_latent": shape[2] if len(shape) > 2 else 0,
                    "width_latent": shape[3] if len(shape) > 3 else 0,
                    # 픽셀 크기 추정 (SDXL 기본 VAE scale factor = 8)
                    "estimated_pixel_height": (shape[2] * 8) if len(shape) > 2 else 0,
                    "estimated_pixel_width":  (shape[3] * 8) if len(shape) > 3 else 0,
                }
        except Exception:
            pass
        # samples 외 키도 함께 반환
        return {"__type__": "latent", "keys": list(value.keys())}

    # ── CONDITIONING 처리 ───────────────────────────────────────
    # ComfyUI CONDITIONING 포맷: list of [Tensor, dict]
    if isinstance(value, list) and len(value) > 0 and isinstance(value[0], (list, tuple)):
        try:
            import torch
            cond_info = []
            for item in value:
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    tensor = item[0]
                    meta = item[1] if len(item) > 1 else {}
                    entry: dict = {}
                    if isinstance(tensor, torch.Tensor):
                        entry["shape"] = list(tensor.shape)
                    if isinstance(meta, dict):
                        # pooled_output shape 등 직렬화 가능한 메타만 추출
                        safe_meta = {}
                        for k, v in meta.items():
                            if isinstance(v, torch.Tensor):
                                safe_meta[k] = {"shape": list(v.shape)}
                            elif isinstance(v, (str, int, float, bool, type(None))):
                                safe_meta[k] = v
                        entry["meta"] = safe_meta
                    cond_info.append(entry)
            return {"__type__": "conditioning", "conditions": cond_info}
        except Exception:
            pass

    # ── PIL Image 처리 ──────────────────────────────────────────
    try:
        from PIL import Image
        if isinstance(value, Image.Image):
            buf = io.BytesIO()
            value.save(buf, format="PNG")
            return {
                "__type__": "image",
                "data": base64.b64encode(buf.getvalue()).decode(),
                "size": list(value.size),
                "mode": value.mode,
            }
    except ImportError:
        pass

    # ── JSON 네이티브 타입 ─────────────────────────────────────
    if isinstance(value, (str, int, float, bool, type(None))):
        return value

    # ── MODEL / CLIP / VAE 및 기타 ComfyUI 내부 객체 ────────────
    # 가중치 직렬화는 불가 → 클래스 정보 + 접근 가능한 메타만 반환
    type_name = type(value).__name__
    module_name = type(value).__module__

    meta: dict = {
        "__type__": "comfy_object",
        "class": type_name,
        "module": module_name,
    }

    # ComfyUI ModelPatcher (MODEL 타입)
    if hasattr(value, "model") and hasattr(value, "load_device"):
        inner = value.model
        meta["comfy_type"] = "MODEL"
        if hasattr(inner, "__class__"):
            meta["model_class"] = inner.__class__.__name__
        if hasattr(value, "load_device"):
            try:
                meta["device"] = str(value.load_device)
            except Exception:
                pass

    # CLIP
    elif hasattr(value, "tokenize") and hasattr(value, "encode_from_tokens"):
        meta["comfy_type"] = "CLIP"
        if hasattr(value, "patcher") and hasattr(value.patcher, "model"):
            meta["model_class"] = value.patcher.model.__class__.__name__

    # VAE
    elif hasattr(value, "decode") and hasattr(value, "encode"):
        meta["comfy_type"] = "VAE"
        if hasattr(value, "first_stage_model"):
            meta["model_class"] = value.first_stage_model.__class__.__name__

    return meta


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
