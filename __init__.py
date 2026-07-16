"""
ComfyBridgeIO — ComfyUI 커스텀 노드 패키지.

ComfyUI는 이 파일을 로드하여 NODE_CLASS_MAPPINGS와
NODE_DISPLAY_NAME_MAPPINGS를 가져간다.
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .nodes.server_routes import register_routes

register_routes()

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
