"""The component library.

Importing this package registers every component ``kind`` in
:data:`opticsschematic.components.base.COMPONENT_REGISTRY`.
"""

from __future__ import annotations

from . import optics  # noqa: F401  (import for registration side effects)
from .base import (
    COMPONENT_REGISTRY,
    Component,
    TextSpec,
    UnknownPortError,
    component_kinds,
    get_component_class,
    register,
)
from .optics import Mirror

__all__ = [
    "COMPONENT_REGISTRY",
    "Component",
    "Mirror",
    "TextSpec",
    "UnknownPortError",
    "component_kinds",
    "get_component_class",
    "register",
]
