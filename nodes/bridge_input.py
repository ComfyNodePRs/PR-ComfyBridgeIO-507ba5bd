"""
BridgeInput 노드 — 워크플로우에서 외부 주입 가능한 입력 포인트.

클라이언트는 class_type이 "BridgeInput"으로 시작하는 노드를 탐색하고
inputs.name 과 입력 딕셔너리 키를 매칭한 뒤 inputs.value를 패치한다.

노드 종류:
- BridgeInput{TYPE} : 타입별 전용 노드 (위젯 + optional 연결 포트)
- BridgeInputANY    : 어떤 타입이든 받는 범용 노드 (연결 포트만)
"""

from typing import Dict, Type

from .any_type import ANY

SUPPORTED_TYPES = {
    "STRING":       ("STRING",       {"default": "", "multiline": True}),
    "INT":          ("INT",          {"default": 0, "min": -2**31, "max": 2**31}),
    "FLOAT":        ("FLOAT",        {"default": 0.0, "min": -1e9, "max": 1e9}),
    "BOOLEAN":      ("BOOLEAN",      {"default": False}),
    "IMAGE":        ("IMAGE",        {}),
    "MASK":         ("MASK",         {}),
    "LATENT":       ("LATENT",       {}),
    "MODEL":        ("MODEL",        {}),
    "CLIP":         ("CLIP",         {}),
    "VAE":          ("VAE",          {}),
    "CONDITIONING": ("CONDITIONING", {}),
}

_PRIMITIVE_TYPES = {"STRING", "INT", "FLOAT", "BOOLEAN"}


def make_bridge_input(type_name: str, comfy_type: str, widget_config: dict):
    """
    타입별 BridgeInput 노드 클래스를 동적으로 생성한다.

    스칼라 타입 (STRING/INT/FLOAT/BOOLEAN):
        - required.value   : 위젯 (직접 입력, 기본값 사용)
        - optional.value_link : 같은 타입의 외부 노드 출력 연결 포트 (연결 시 우선)
        → 일반 사용자는 위젯으로 값 입력, AI/개발자는 value_link로 노드 연결

    복합 타입 (IMAGE/MASK/LATENT/MODEL/CLIP/VAE/CONDITIONING):
        - optional.value   : 외부 노드 출력 연결 포트만
    """
    is_primitive = type_name in _PRIMITIVE_TYPES

    class BridgeInputNode:
        CATEGORY = "ComfyBridgeIO"
        FUNCTION = "passthrough"
        RETURN_TYPES = (comfy_type,)
        RETURN_NAMES = ("value",)

        @classmethod
        def INPUT_TYPES(cls):
            if is_primitive:
                return {
                    "required": {
                        "name":  ("STRING", {"default": "input_name"}),
                        "value": (comfy_type, widget_config),   # 위젯 (직접 입력)
                    },
                    "optional": {
                        "value_link": (comfy_type, {}),          # 외부 노드 연결 (우선)
                    },
                }
            else:
                return {
                    "required": {
                        "name": ("STRING", {"default": "input_name"}),
                    },
                    "optional": {
                        "value": (comfy_type, {}),
                    },
                }

        def passthrough(self, name: str, value=None, value_link=None):
            # 스칼라 타입: value_link(외부 연결)가 있으면 우선, 없으면 value(위젯) 사용
            # 복합 타입: value(연결 포트)만 사용
            actual = value_link if value_link is not None else value
            return (actual,)

    BridgeInputNode.__name__ = f"BridgeInput{type_name}"
    BridgeInputNode.__qualname__ = f"BridgeInput{type_name}"
    return BridgeInputNode


class BridgeInputANY:
    """
    범용 BridgeInput 노드.
    어떤 타입의 노드 출력이든 연결 가능하며, 그대로 다운스트림에 전달한다.
    타입 검증이 없으므로 연결 자유도가 가장 높다.

    사용 사례:
    - 타입을 미리 알 수 없는 동적 워크플로우
    - 여러 경로의 출력을 하나의 브리지로 집약
    - AI가 워크플로우 구조를 분석 후 임의 값 주입
    """
    CATEGORY = "ComfyBridgeIO"
    FUNCTION = "passthrough"
    RETURN_TYPES = (ANY,)
    RETURN_NAMES = ("value",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "input_name"}),
            },
            "optional": {
                "value": (ANY, {}),  # 어떤 타입이든 연결 가능
            },
        }

    def passthrough(self, name: str, value=None):
        return (value,)


class BridgeInputSEED:
    """
    시드 값을 유연하게 제어하는 BridgeInput.

    모드 선택:
    - "fixed": 정해진 시드 값 사용 (value 위젯)
    - "increment": 배치 실행 시 시드를 1씩 증가
    - "random": ComfyUI의 난수 생성기 사용

    사용 사례:
    - 반복 가능한 결과: fixed 모드
    - 다양한 변형 생성: increment 또는 random 모드
    """
    CATEGORY = "ComfyBridgeIO"
    FUNCTION = "get_seed"
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("seed",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "seed"}),
                "mode": (["fixed", "increment", "random"], {"default": "fixed"}),
                "value": ("INT", {"default": 0, "min": 0, "max": 2**31-1}),
            }
        }

    def get_seed(self, name: str, mode: str, value: int) -> tuple:
        # 클라이언트가 mode와 value를 관리
        # 워크플로우에서는 단순히 value를 반환
        return (value,)


# 모든 타입의 BridgeInput 클래스를 미리 생성
BRIDGE_INPUT_CLASSES: Dict[str, Type] = {}
for _type_name, (_comfy_type, _widget_cfg) in SUPPORTED_TYPES.items():
    _cls = make_bridge_input(_type_name, _comfy_type, _widget_cfg)
    BRIDGE_INPUT_CLASSES[f"BridgeInput{_type_name}"] = _cls

# BridgeInputANY와 BridgeInputSEED 추가
BRIDGE_INPUT_CLASSES["BridgeInputANY"] = BridgeInputANY
BRIDGE_INPUT_CLASSES["BridgeInputSEED"] = BridgeInputSEED
