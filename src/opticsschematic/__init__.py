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
    Beamsplitter,
    BeamStop,
    Camera,
    Component,
    EnergyMeter,
    Iris,
    Lens,
    Mirror,
    NDFilter,
    Polarizer,
    Sample,
    Shutter,
    UnknownPortError,
    Waveplate,
    Window,
    component_kinds,
    get_component_class,
)
from .geometry import BBox, Vec2
from .style import FIGURE_WIDTHS_MM, Style

__version__ = "0.1.0"

__all__ = [
    "COMPONENT_REGISTRY",
    "FIGURE_WIDTHS_MM",
    "BBox",
    "Beam",
    "BeamRouteError",
    "BeamStop",
    "Beamsplitter",
    "Bench",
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
    "Style",
    "UnknownPortError",
    "Vec2",
    "Waveplate",
    "Window",
    "__version__",
    "component_kinds",
    "get_component_class",
]
