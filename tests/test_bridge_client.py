import pytest
from client.result import BridgeResult


@pytest.mark.asyncio
async def test_bridge_result_get():
    result = BridgeResult({"caption": "hello", "score": 0.95})
    assert result.get("caption") == "hello"
    assert result.get("score") == 0.95
    assert result.get("missing") is None
    assert result.keys() == ["caption", "score"]
