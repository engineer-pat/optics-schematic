"""Dimension lines: a measured distance drawn the way a mechanical drawing does it.

:func:`dimension_artists` is the shared drawing routine -- extension lines from
the two features, a dimension line with arrowheads, and the value as text.  The
:class:`Cryostat` uses it for its built-in callouts; :class:`Dimension` exposes
it as a component, so any two points on the bench -- ports of different
components included -- can be dimensioned::

    - id: wd
      kind: dimension
      start: "asph:out"
      end: "cryo:sample"
      offset: -18
      text: "WD 200 mm"
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from matplotlib.artist import Artist

from ..geometry import BBox, Vec2
from ..style import Style
from ._draw import Z_FACE, arrow, double_arrow, line
from .base import Component, TextSpec, UnknownPortError, register

__all__ = ["ALONG", "TEXT_AT", "Dimension", "DimensionGeometry", "dimension_artists", "measure"]

#: ``aligned`` measures the straight-line distance; ``x`` / ``y`` measure only
#: that component of the separation, the way a drawing dimensions a gap
ALONG = ("aligned", "x", "y")
#: where the value goes: beside the middle of the line, or past one end
TEXT_AT = ("middle", "start", "end")

#: how far extension lines run past the dimension line, mm
_OVERSHOOT = 1.2
#: gap between a feature and the start of its extension line, mm
_GAP = 0.8
#: text clearance from the dimension line, points
_TEXT_PT = 2.0


@dataclass(frozen=True)
class DimensionGeometry:
    """Where a dimension's pieces land, in whatever frame the inputs were in."""

    #: the two ends of the dimension line itself
    a: Vec2
    b: Vec2
    #: unit vector from the features toward the dimension line
    normal: Vec2
    #: the measured value, mm
    value: float


def measure(p0: Vec2, p1: Vec2, offset: float = 0.0, along: str = "aligned") -> DimensionGeometry:
    """Lay out a dimension between ``p0`` and ``p1``.

    ``offset`` moves the dimension line off the features: for ``aligned`` it is
    measured along the left normal of ``p0 -> p1``; for ``x`` it is vertical
    (positive is up, from the higher feature) and for ``y`` horizontal
    (positive is right, from the feature further right).
    """
    if along not in ALONG:
        raise ValueError(f"along must be one of {', '.join(ALONG)}, got {along!r}")
    if along == "x":
        sign = 1.0 if offset >= 0 else -1.0
        y = (max(p0.y, p1.y) if sign > 0 else min(p0.y, p1.y)) + offset
        return DimensionGeometry(Vec2(p0.x, y), Vec2(p1.x, y), Vec2(0.0, sign), abs(p1.x - p0.x))
    if along == "y":
        sign = 1.0 if offset >= 0 else -1.0
        x = (max(p0.x, p1.x) if sign > 0 else min(p0.x, p1.x)) + offset
        return DimensionGeometry(Vec2(x, p0.y), Vec2(x, p1.y), Vec2(sign, 0.0), abs(p1.y - p0.y))
    d = p1 - p0
    n = d.unit().perp()
    if offset < 0:
        n = -n
    shift = n * abs(offset)
    return DimensionGeometry(p0 + shift, p1 + shift, n, d.norm)


def dimension_artists(
    p0: Vec2,
    p1: Vec2,
    style: Style,
    *,
    offset: float = 0.0,
    along: str = "aligned",
    text: str | None = None,
    fmt: str = "{:.1f} mm",
    value: float | None = None,
    frame_angle: float = 0.0,
    extension: bool = True,
    head: float = 1.6,
    color: str = "text_muted",
    text_at: str = "middle",
) -> tuple[list[Artist], TextSpec, list[Vec2]]:
    """Artists, the value text and the extreme points of one dimension.

    All coordinates are in one frame (a component's local frame, or the table).
    ``frame_angle`` is that frame's rotation on the table: text is drawn
    horizontal, so which side of the line it sits on is decided in table
    coordinates.  ``text_at`` is ``middle`` (beside the line), or ``start`` /
    ``end`` (just past that end of the line, for a dimension too short to hold
    its own value).
    """
    if text_at not in TEXT_AT:
        raise ValueError(f"text_at must be one of {', '.join(TEXT_AT)}, got {text_at!r}")
    geo = measure(p0, p1, offset, along)
    artists: list[Artist] = []
    points = [p0, p1, geo.a, geo.b]

    if extension:
        for feature, end in ((p0, geo.a), (p1, geo.b)):
            run = end - feature
            if run.norm <= _GAP:
                continue
            u = run.unit()
            start = feature + u * _GAP
            stop = end + u * _OVERSHOOT
            artists.append(
                line([start, stop], style, color=color, lw=style.lw_hairline, zorder=Z_FACE)
            )
            points.append(stop)

    span = geo.b - geo.a
    if span.norm >= 3.0 * head:
        artists.append(
            double_arrow(geo.a, geo.b, style, color=color, lw=style.lw_hairline, head=head)
        )
    elif span.norm > 0:
        # too short for arrowheads inside: point them in from outside
        u = span.unit()
        tail = 2.5 * head
        artists.append(
            arrow(geo.a - u * tail, geo.a, style, color=color, lw=style.lw_hairline, head=head)
        )
        artists.append(
            arrow(geo.b + u * tail, geo.b, style, color=color, lw=style.lw_hairline, head=head)
        )
        artists.append(line([geo.a, geo.b], style, color=color, lw=style.lw_hairline))
        points += [geo.a - u * tail, geo.b + u * tail]

    shown = text if text is not None else fmt.format(geo.value if value is None else value)
    mid = (geo.a + geo.b) * 0.5
    n = geo.normal.rotated(frame_angle)  # the text side, on the page
    if text_at != "middle" and span.norm > 0:
        u = span.unit() if text_at == "end" else -span.unit()
        mid = geo.b if text_at == "end" else geo.a
        if span.norm < 3.0 * head:
            mid = mid + u * (2.5 * head)  # past the outside arrowhead
        along_page = u.rotated(frame_angle)
        side = geo.normal.rotated(frame_angle)
        # past the end along the line, and hanging toward the dimension's side
        # so stacked callouts step away from the features instead of colliding
        if abs(along_page.y) >= abs(along_page.x):
            ha = "left" if side.x > 0 else "right"
            va = "bottom" if along_page.y > 0 else "top"
        else:
            ha = "left" if along_page.x > 0 else "right"
            va = "bottom" if side.y > 0 else "top"
        n = along_page
    if text_at == "middle" or span.norm == 0:
        if abs(n.x) > abs(n.y):
            ha, va = ("left" if n.x > 0 else "right"), "center"
        else:
            ha, va = "center", ("bottom" if n.y > 0 else "top")
    spec = TextSpec(
        xy=(mid.x, mid.y),
        text=shown,
        offset_pt=(n.x * _TEXT_PT, n.y * _TEXT_PT),
        size_token="part",
        color="text_muted",
        ha=ha,
        va=va,
    )
    return artists, spec, points


def resolve_point(ref: Any, components: Mapping[str, Component], where: str) -> Vec2:
    """A component id, an ``"id:port"`` reference or an ``[x, y]`` point, on the table."""
    if isinstance(ref, str):
        cid, _, port = ref.partition(":")
        comp = components.get(cid.strip())
        if comp is None:
            raise KeyError(
                f"{where}: unknown component id {cid.strip()!r}; "
                f"known ids: {', '.join(sorted(components))}"
            )
        try:
            return comp.port(port.strip() or None)
        except UnknownPortError as exc:
            raise KeyError(f"{where}: {exc}") from None
    if isinstance(ref, Sequence) and len(ref) == 2:
        try:
            return Vec2.of(ref)
        except (TypeError, ValueError):
            pass
    raise KeyError(
        f"{where}: expected a component id, an 'id:port' reference or [x, y], got {ref!r}"
    )


@register("dimension")
@dataclass
class Dimension(Component):
    """A dimension line between two points, ports or components.

    Parameters
    ----------
    start, end:
        A component id, an ``"id:port"`` reference or an ``[x, y]`` point.
        Ports track their components when they move.
    offset:
        Distance from the features to the dimension line, mm.  The sign picks
        the side (see :func:`measure`).
    along:
        ``aligned`` (default), ``x`` or ``y``.
    text:
        Text to show instead of the measured value.  Use it on a compressed
        figure, where the drawn distance is not the real one.
    value / fmt:
        A number to format with ``fmt`` instead of the measured distance, and
        the format (default ``"{:.1f} mm"``).
    text_at:
        ``middle`` (default), or ``start`` / ``end`` to put the value past that
        end of the line.
    """

    start: Any = None
    end: Any = None
    offset: float = 8.0
    along: str = "aligned"
    text: str | None = None
    value: float | None = None
    fmt: str = "{:.1f} mm"
    extension: bool = True
    text_at: str = "middle"

    requires_pos = False
    parts_table_include = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.offset = float(self.offset)
        if self.along not in ALONG:
            raise ValueError(
                f"dimension {self.id!r}: along must be one of {', '.join(ALONG)}, "
                f"got {self.along!r}"
            )
        # drawn directly in table coordinates
        self.pos = (0.0, 0.0)
        self.angle = 0.0
        self._ends: tuple[Vec2, Vec2] | None = None

    def resolve_links(self, components: Mapping[str, Component]) -> None:
        where = f"dimension {self.id!r}"
        if self.start is None or self.end is None:
            raise KeyError(f"{where}: needs both 'start' and 'end'")
        self._ends = (
            resolve_point(self.start, components, f"{where} start"),
            resolve_point(self.end, components, f"{where} end"),
        )

    def _draw(self, style: Style):
        if self._ends is None:
            return [], None, []
        return dimension_artists(
            *self._ends,
            style,
            offset=self.offset,
            along=self.along,
            text=self.text,
            fmt=self.fmt,
            value=self.value,
            extension=self.extension,
            text_at=self.text_at,
        )

    def measured(self) -> float | None:
        """The drawn distance in mm, once links are resolved."""
        if self._ends is None:
            return None
        return measure(*self._ends, self.offset, self.along).value

    def local_patches(self, style: Style) -> list[Artist]:
        return self._draw(style)[0]

    def local_texts(self, style: Style) -> list[TextSpec]:
        spec = self._draw(style)[1]
        return [spec] if spec is not None else []

    def label_lines(self, style: Style) -> list[tuple[str, str, str]]:
        return []

    def local_ports(self) -> dict[str, tuple[float, float]]:
        if self._ends is None:
            return {"center": (0.0, 0.0), "in": (0.0, 0.0), "out": (0.0, 0.0)}
        a, b = self._ends
        mid = (a + b) * 0.5
        return {"center": mid.as_tuple(), "in": a.as_tuple(), "out": b.as_tuple()}

    def local_bbox(self) -> BBox:
        if self._ends is None:
            return BBox(-1.0, -1.0, 1.0, 1.0)
        geo = measure(*self._ends, self.offset, self.along)
        return BBox.from_points([*self._ends, geo.a, geo.b]).expanded(_OVERSHOOT)
