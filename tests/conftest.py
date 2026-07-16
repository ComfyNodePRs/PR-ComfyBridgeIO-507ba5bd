"""pytest 설정 — 프로젝트 루트를 sys.path에 추가."""
import sys
from pathlib import Path

# 프로젝트 루트 추가 (nodes, client 직접 임포트 가능하게)
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
