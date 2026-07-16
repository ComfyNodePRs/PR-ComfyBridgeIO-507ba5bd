from .bridge_input import BRIDGE_INPUT_CLASSES, SUPPORTED_TYPES
from .bridge_output import BridgeOutput

NODE_CLASS_MAPPINGS: dict[str, type] = {}
NODE_DISPLAY_NAME_MAPPINGS: dict[str, str] = {}

# BridgeInput 타입별 등록
for node_id, cls in BRIDGE_INPUT_CLASSES.items():
    type_name = node_id[len("BridgeInput"):]
    NODE_CLASS_MAPPINGS[node_id] = cls
    NODE_DISPLAY_NAME_MAPPINGS[node_id] = f"Bridge Input ({type_name})"

# BridgeOutput 등록
NODE_CLASS_MAPPINGS["BridgeOutput"] = BridgeOutput
NODE_DISPLAY_NAME_MAPPINGS["BridgeOutput"] = "Bridge Output"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
