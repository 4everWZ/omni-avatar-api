"""Backend protocol and shared validation/cancellation primitives for image workers."""

from typing import Any, Protocol, runtime_checkable


class Cancelled(Exception):
    pass


class ImageValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def check_cancelled(cancelled: Any) -> None:
    if cancelled.is_set():
        raise Cancelled()


@runtime_checkable
class ImageBackend(Protocol):
    def capabilities(self) -> dict[str, Any]:
        ...

    def free_memory(self) -> int:
        ...

    def prepare(self, payload: dict[str, Any], cancelled: Any) -> Any:
        ...

    def generate(self, prepared: Any, cancelled: Any) -> dict[str, Any]:
        ...
