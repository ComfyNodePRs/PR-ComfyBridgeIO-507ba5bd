class AnyType(str):
    """
    ComfyUI 타입 검증을 통과하는 와일드카드 타입.
    __ne__를 항상 False로 반환하여 어떤 타입과도 동등 비교된다.
    """
    def __ne__(self, other: object) -> bool:
        return False

ANY = AnyType("*")
