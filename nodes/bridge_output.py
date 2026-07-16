"""
BridgeOutput 노드 — 워크플로우 결과를 이름으로 태깅하는 출력 포인트.

OUTPUT_NODE = True 로 선언하여 ComfyUI가 실행을 보장.
실행 결과는 서버 메모리(server_routes.store_bridge_result)에 저장되며
GET /comfybridge/results/{prompt_id} 로 회수 가능.
"""

from .any_type import ANY
from .server_routes import store_bridge_result


class BridgeOutput:
    CATEGORY = "ComfyBridgeIO"
    FUNCTION = "capture"
    OUTPUT_NODE = True
    RETURN_TYPES = ()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name":  ("STRING", {"default": "output_name"}),
                "value": (ANY, {}),
            },
            "hidden": {
                "prompt_id": "PROMPT_ID",
                "unique_id": "UNIQUE_ID",
            },
        }

    def capture(self, name: str, value, prompt_id: str, unique_id: str):
        store_bridge_result(prompt_id=prompt_id, name=name, value=value)
        return {}
