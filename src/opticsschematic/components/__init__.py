"""The component library.

Importing this package registers every component ``kind`` in
:data:`opticsschematic.components.base.COMPONENT_REGISTRY`.
"""

from __future__ import annotations

from . import (  # noqa: F401  (imported for registration side effects)
    cryo,
    detectors,
    dimension,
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
from .cryo import CRYOSTAT_DIMENSIONS, Cryostat
from .detectors import BeamStop, Camera, EnergyMeter, Sample
from .dimension import Dimension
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
    "CRYOSTAT_DIMENSIONS",
    "Annotation",
    "BeamExpander",
    "BeamStop",
    "Beamsplitter",
    "Box",
    "Camera",
    "Component",
    "Cryostat",
    "Dewar",
    "Dimension",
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
