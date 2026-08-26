"""The component library.

Importing this package registers every component ``kind`` in
:data:`opticsschematic.components.base.COMPONENT_REGISTRY`.
"""

from __future__ import annotations

from . import detectors, optics  # noqa: F401  (imported for registration side effects)
from .base import (
    COMPONENT_REGISTRY,
    Component,
    TextSpec,
    UnknownPortError,
    component_kinds,
    get_component_class,
    register,
)
from .detectors import BeamStop, Camera, EnergyMeter, Sample
from .optics import (
    Beamsplitter,
    Iris,
    Lens,
    Mirror,
    NDFilter,
    Polarizer,
    Shutter,
    Waveplate,
    Window,
)

__all__ = [
    "COMPONENT_REGISTRY",
    "BeamStop",
    "Beamsplitter",
    "Camera",
    "Component",
    "EnergyMeter",
    "Iris",
    "Lens",
    "Mirror",
    "NDFilter",
    "Polarizer",
    "Sample",
    "Shutter",
    "TextSpec",
    "UnknownPortError",
    "Waveplate",
    "Window",
    "component_kinds",
    "get_component_class",
    "register",
]
