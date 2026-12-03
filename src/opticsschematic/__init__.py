"""opticsschematic -- publication-quality optical bench schematics from YAML.

    from opticsschematic import Bench
    Bench.from_yaml("bench.yml").save("bench.pdf", width_mm="double")

Coordinates are optical-table millimetres, origin bottom-left.  Figures are
created at their true physical width, so point sizes land correctly in print.
"""

from __future__ import annotations

from .beam import Beam, BeamRouteError
from .bench import Bench
from .components import (
    COMPONENT_REGISTRY,
    Annotation,
    BeamExpander,
    Beamsplitter,
    BeamStop,
    Box,
    Camera,
    Component,
    Cryostat,
    Dewar,
    Dimension,
    EnergyMeter,
    Iris,
    Lens,
    Mirror,
    NDFilter,
    Polarizer,
    Sample,
    Shutter,
    Stage,
    Umbilical,
    UnknownPortError,
    Waveplate,
    WedgePlate,
    Window,
    component_kinds,
    get_component_class,
)
from .geometry import BBox, Vec2
from .parts import parts_rows
from .reflections import ReflectionProblem, check_reflections
from .style import FIGURE_WIDTHS_MM, Style

__version__ = "0.1.0"

__all__ = [
    "COMPONENT_REGISTRY",
    "FIGURE_WIDTHS_MM",
    "Annotation",
    "BBox",
    "Beam",
    "BeamExpander",
    "BeamRouteError",
    "BeamStop",
    "Beamsplitter",
    "Bench",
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
    "ReflectionProblem",
    "Sample",
    "Shutter",
    "Stage",
    "Style",
    "Umbilical",
    "UnknownPortError",
    "Vec2",
    "Waveplate",
    "WedgePlate",
    "Window",
    "__version__",
    "check_reflections",
    "component_kinds",
    "get_component_class",
    "parts_rows",
]
