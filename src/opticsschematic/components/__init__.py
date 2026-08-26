"""The component library.

Importing this package registers every component ``kind`` in
:data:`opticsschematic.components.base.COMPONENT_REGISTRY`.
"""

from __future__ import annotations

from . import (  # noqa: F401  (imported for registration side effects)
    detectors,
    mechanics,
    optics,
    sources,
)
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
from .mechanics import Annotation, Dewar, Stage
from .optics import (
    BeamExpander,
    Beamsplitter,
    Iris,
    Lens,
    Mirror,
    NDFilter,
    Polarizer,
    Shutter,
    Waveplate,
    WedgePlate,
    Window,
)
from .sources import Box, Umbilical

__all__ = [
    "COMPONENT_REGISTRY",
    "Annotation",
    "BeamExpander",
    "BeamStop",
    "Beamsplitter",
    "Box",
    "Camera",
    "Component",
    "Dewar",
    "EnergyMeter",
    "Iris",
    "Lens",
    "Mirror",
    "NDFilter",
    "Polarizer",
    "Sample",
    "Shutter",
    "Stage",
    "TextSpec",
    "Umbilical",
    "UnknownPortError",
    "Waveplate",
    "WedgePlate",
    "Window",
    "component_kinds",
    "get_component_class",
    "register",
]
