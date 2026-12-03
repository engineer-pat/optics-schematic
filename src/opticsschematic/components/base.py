"""The :class:`Component` ABC, the kind registry and the text-spec container.

Every component draws itself in **local coordinates**, centred on its own
origin and unrotated.  Placement is an affine transform applied at draw time::

    t = Affine2D().rotate_deg(self.angle).translate(*self.pos) + ax.transData

Subclasses therefore never do trigonometry.  Ports and bounding boxes go
through the same transform, so a component that draws correctly at angle 0
connects correctly at any angle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

from matplotlib.artist import Artist
from matplotlib.transforms import Affine2D

from ..geometry import BBox, PointLike, Vec2, local_to_global, mpl_transform
from ..style import Style

__all__ = [
    "COMPONENT_REGISTRY",
    "Component",
    "TextSpec",
    "UnknownPortError",
    "component_kinds",
    "get_component_class",
    "register",
]


class UnknownPortError(KeyError):
    """Raised when a beam path addresses a port a component does not have."""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.args[0] if self.args else super().__str__()


@dataclass
class TextSpec:
    """A piece of text a component wants drawn, positioned in *local* coordinates.

    Text is placed in data coordinates and stays horizontal regardless of the
    component angle.  A component that genuinely wants rotated text (a stage
    axis label, say) opts in with ``rotate=True``.
    """

    xy: tuple[float, float]
    text: str
    #: extra offset from ``xy`` in typographic points.  Text metrics live in
    #: points, so anything stacked by line height must be offset here rather
    #: than in millimetres, which would rescale with the figure.
    offset_pt: tuple[float, float] = (0.0, 0.0)
    size: float | None = None
    size_token: str = "label"
    color: str = "text"
    ha: str = "center"
    va: str = "center"
    weight: str = "normal"
    italic: bool = False
    rotate: bool = False
    zorder: float = 6.0

    def resolved_size(self, style: Style) -> float:
        if self.size is not None:
            return float(self.size)
        return {
            "label": style.fs_label,
            "part": style.fs_part,
            "annotation": style.fs_annotation,
            "id": style.fs_id,
            "badge": style.fs_badge,
        }.get(self.size_token, style.fs_label)


#: kind name -> component class
COMPONENT_REGISTRY: dict[str, type[Component]] = {}


def register(kind: str):
    """Class decorator registering a component under its YAML ``kind`` name."""

    def wrap(cls: type[Component]) -> type[Component]:
        key = kind.strip().lower()
        if key in COMPONENT_REGISTRY:
            raise RuntimeError(f"component kind {key!r} is already registered")
        COMPONENT_REGISTRY[key] = cls
        cls.kind = key
        return cls

    return wrap


def component_kinds() -> list[str]:
    """Every registered ``kind`` name, sorted."""
    return sorted(COMPONENT_REGISTRY)


def get_component_class(kind: str) -> type[Component]:
    key = str(kind).strip().lower()
    try:
        return COMPONENT_REGISTRY[key]
    except KeyError:
        raise KeyError(
            f"unknown component kind {kind!r}; known kinds are {', '.join(component_kinds())}"
        ) from None


@dataclass
class Component(ABC):
    """Base class for everything that can sit on the bench.

    Parameters
    ----------
    id:
        Unique identifier, used by beam paths and the parts table.
    pos:
        Placement of the component origin, in table millimetres.
    angle:
        Rotation of the component about its origin, degrees counter-clockwise.
    label / part / vendor / note:
        Human name, catalogue number, vendor and role.  ``note`` appears only
        in the parts table.
    label_pos:
        ``"auto"``, a compass point (``"N"``, ``"NE"``, ...) or an explicit
        ``(dx, dy)`` offset in millimetres from the component origin.  A
        compass point clears the drawn body by ``style.label_offset_mm``; an
        explicit offset is taken literally.
    hide_label:
        Draw the component without its label block (it still appears in the
        parts table).
    show_part:
        Draw the catalogue number under the name.  Set it false on the second
        and later copies of a repeated part: the figure stays readable and the
        parts table still carries every number.
    """

    id: str
    pos: tuple[float, float] = (0.0, 0.0)
    angle: float = 0.0
    label: str | None = None
    part: str | None = None
    vendor: str | None = None
    note: str | None = None
    label_pos: str | tuple[float, float] = "auto"
    hide_label: bool = False
    show_part: bool = True
    extra: dict[str, Any] = field(default_factory=dict, repr=False)

    #: set by :func:`register`
    kind: ClassVar[str] = "component"
    #: YAML keys accepted beyond the dataclass fields (aliases and pass-through
    #: annotations); anything else in a component entry is a validation error
    EXTRA_KEYS: ClassVar[tuple[str, ...]] = ("controller",)
    #: whether a YAML entry must carry an explicit ``pos``
    requires_pos: ClassVar[bool] = True
    #: components that are decoration rather than hardware are left out of the
    #: parts table's "not on any beam" section
    parts_table_include: ClassVar[bool] = True
    #: how :func:`~opticsschematic.reflections.check_reflections` treats a beam
    #: that turns here: ``"mirror"`` reflects from its coated front face only,
    #: ``"splitter"`` reflects from either face and also transmits,
    #: ``"transmissive"`` must not turn a beam at all, and ``None`` (sources,
    #: detectors, boxes, ...) is not checked
    optical_role: ClassVar[str | None] = None
    #: ports that lie on the reflecting surface; a beam vertex at any other
    #: port of a mirror or splitter is not checked
    REFLECT_PORTS: ClassVar[tuple[str, ...]] = ("center", "in", "out", "reflect", "face")

    def __post_init__(self) -> None:
        #: line in the source YAML, when the component came from a file
        self.source_line: int | None = None
        self.pos = tuple(float(v) for v in self.pos)  # type: ignore[assignment]
        self.angle = float(self.angle)
        if isinstance(self.label_pos, (list, tuple)):
            self.label_pos = tuple(float(v) for v in self.label_pos)  # type: ignore[assignment]

    # -- placement --------------------------------------------------------
    @property
    def origin(self) -> Vec2:
        return Vec2.of(self.pos)

    def transform(self, ax) -> Affine2D:
        """The local-to-display transform for this component's artists."""
        return mpl_transform(self.pos, self.angle) + ax.transData

    def to_global(self, point: PointLike) -> Vec2:
        """Map one local point into table coordinates."""
        return Vec2.of(local_to_global([point], self.pos, self.angle)[0])

    # -- geometry the subclass provides -----------------------------------
    @abstractmethod
    def local_patches(self, style: Style) -> list[Artist]:
        """Artists drawn in local coordinates.  The caller applies the transform."""

    @abstractmethod
    def local_bbox(self) -> BBox:
        """Bounding box of the drawing, in local coordinates."""

    def local_texts(self, style: Style) -> list[TextSpec]:
        """Text belonging to the component itself (box titles, badges, ...)."""
        return []

    def draft_patches(self, style: Style) -> list[Artist]:
        """Extra local-coordinate artists drawn only in the draft style."""
        return []

    def resolve_links(self, components: Mapping[str, Component]) -> None:
        """Hook for components that refer to other components by id.

        Called before every render, so a stage's payload outline or a cable
        run follows the components it names when they move.
        """
        return None

    def local_ports(self) -> dict[str, tuple[float, float]]:
        """Named connection points in local coordinates.

        The default gives every component ``center``/``in``/``out`` at its
        origin, which is the right schematic answer for most parts.
        """
        return {"center": (0.0, 0.0), "in": (0.0, 0.0), "out": (0.0, 0.0)}

    # -- resolved geometry -------------------------------------------------
    def port(self, name: str | None = None) -> Vec2:
        """A named connection point in table coordinates."""
        key = (name or "center").strip()
        ports = self.local_ports()
        if key not in ports:
            raise UnknownPortError(
                f"component {self.id!r} ({self.kind}) has no port {key!r}; "
                f"available ports: {', '.join(sorted(ports))}"
            )
        return self.to_global(ports[key])

    def local_surface_normal(self, port: str | None = None) -> tuple[float, float] | None:
        """Outward normal of the reflecting surface ``port`` lies on, in local coordinates.

        ``None`` when the component does not reflect or the port is not on its
        reflecting surface.  The default is the local ``x = 0`` plane facing
        ``-x``, which is the convention every flat optic here is drawn in.
        """
        if self.optical_role not in ("mirror", "splitter"):
            return None
        if (port or "center").strip() not in self.REFLECT_PORTS:
            return None
        return (-1.0, 0.0)

    def surface_normal(self, port: str | None = None) -> Vec2 | None:
        """:meth:`local_surface_normal` rotated into table coordinates."""
        n = self.local_surface_normal(port)
        if n is None:
            return None
        return Vec2.of(n).rotated(self.angle).unit()

    def ports(self) -> dict[str, Vec2]:
        return {k: self.to_global(v) for k, v in self.local_ports().items()}

    def extent(self) -> BBox:
        """Axis-aligned bounding box of the drawing, in table coordinates."""
        local = self.local_bbox()
        return BBox.from_points(local_to_global(local.corners, self.pos, self.angle))

    # -- label copy --------------------------------------------------------
    def label_lines(self, style: Style) -> list[tuple[str, str, str]]:
        """The label block as ``(text, size_token, colour_token)`` rows."""
        lines: list[tuple[str, str, str]] = []
        if self.label:
            lines.append((self.label, "label", "text"))
        if self.part and self.show_part:
            lines.append((self.part, "part", "text_muted"))
        controller = getattr(self, "controller", None) or (self.extra or {}).get("controller")
        if controller:
            lines.append((str(controller), "part", "text_muted"))
        return lines

    # -- construction ------------------------------------------------------
    @classmethod
    def field_names(cls) -> set[str]:
        return {f.name for f in fields(cls)} - {"extra"}

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> Component:
        """Build from a plain dict (one YAML ``components:`` entry, minus ``kind``)."""
        known = cls.field_names()
        kwargs = {k: v for k, v in spec.items() if k in known}
        extra = {k: v for k, v in spec.items() if k not in known}
        # extra goes in through the constructor so __post_init__ can consume
        # the keys it understands (lens variant aliases, for instance)
        return cls(**kwargs, extra=extra)

    def describe(self) -> str:
        bits = [f"{self.kind} {self.id!r}"]
        if self.label:
            bits.append(self.label)
        return " - ".join(bits)
