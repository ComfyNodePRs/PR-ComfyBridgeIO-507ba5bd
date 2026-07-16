from typing import Dict, Type

from .bridge_input import BRIDGE_INPUT_CLASSES, SUPPORTED_TYPES, BridgeInputANY
from .bridge_output import BridgeOutput

NODE_CLASS_MAPPINGS: Dict[str, Type] = {}
NODE_DISPLAY_NAME_MAPPINGS: Dict[str, str] = {}

# BridgeInput 타입별 등록 (BridgeInputANY 포함)
for node_id, cls in BRIDGE_INPUT_CLASSES.items():
    NODE_CLASS_MAPPINGS[node_id] = cls
    if node_id == "BridgeInputANY":
        NODE_DISPLAY_NAME_MAPPINGS[node_id] = "Bridge Input (ANY ✦)"
    else:
        type_name = node_id[len("BridgeInput"):]
        NODE_DISPLAY_NAME_MAPPINGS[node_id] = f"Bridge Input ({type_name})"

# BridgeOutput 등록
NODE_CLASS_MAPPINGS["BridgeOutput"] = BridgeOutput
NODE_DISPLAY_NAME_MAPPINGS["BridgeOutput"] = "Bridge Output"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
