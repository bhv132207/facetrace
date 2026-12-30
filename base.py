"""Common interface for all FaceTrace model wrappers."""

from abc import ABC, abstractmethod
from typing import Any, Dict


class ModelUnavailableError(RuntimeError):
    """Raised when a model cannot be loaded or its weights/dependencies are missing."""


class BaseModelWrapper(ABC):
    """Base class defining the uniform lifecycle for every model in /models."""

    name: str = "base"

    def __init__(self, config: Dict[str, Any] | None = None, device: str = "cpu") -> None:
        self.config: Dict[str, Any] = config or {}
        self.enabled: bool = bool(self.config.get("enabled", False))
        self.device: str = device
        self.is_loaded: bool = False
        self.last_error: str | None = None

    @abstractmethod
    def load(self) -> None:
        """Load pretrained weights into memory once."""

    def unload(self) -> None:
        """Release model resources."""
        self.is_loaded = False

    @abstractmethod
    def predict(self, *args: Any, **kwargs: Any) -> Any:
        """Run inference."""

    def status(self) -> Dict[str, Any]:
        """Return diagnostic status for /health and startup logs."""
        return {
            "name": self.name,
            "enabled": self.enabled,
            "device": self.device,
            "loaded": self.is_loaded,
            "error": self.last_error,
        }
