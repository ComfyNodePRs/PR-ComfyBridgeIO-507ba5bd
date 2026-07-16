"""
BridgeInput 노드 — 워크플로우에서 외부 주입 가능한 입력 포인트.

클라이언트는 class_type이 "BridgeInput"으로 시작하는 노드를 탐색하고
inputs.name 과 입력 딕셔너리 키를 매칭한 뒤 inputs.value를 패치한다.
"""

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
    """타입별 BridgeInput 노드 클래스를 동적으로 생성한다."""
    is_primitive = type_name in _PRIMITIVE_TYPES

    class BridgeInputNode:
        CATEGORY = "ComfyBridgeIO"
        FUNCTION = "passthrough"
        RETURN_TYPES = (comfy_type,)
        RETURN_NAMES = ("value",)

        @classmethod
        def INPUT_TYPES(cls):
            inputs = {
                "required": {
                    "name": ("STRING", {"default": "input_name"}),
                }
            }
            if is_primitive:
                inputs["required"]["value"] = (comfy_type, widget_config)
            else:
                inputs["optional"] = {"value": (comfy_type, {})}
            return inputs

        def passthrough(self, name: str, value=None):
            return (value,)

    BridgeInputNode.__name__ = f"BridgeInput{type_name}"
    BridgeInputNode.__qualname__ = f"BridgeInput{type_name}"
    return BridgeInputNode


# 모든 타입의 BridgeInput 클래스를 미리 생성
BRIDGE_INPUT_CLASSES: dict[str, type] = {}
for _type_name, (_comfy_type, _widget_cfg) in SUPPORTED_TYPES.items():
    _cls = make_bridge_input(_type_name, _comfy_type, _widget_cfg)
    BRIDGE_INPUT_CLASSES[f"BridgeInput{_type_name}"] = _cls
