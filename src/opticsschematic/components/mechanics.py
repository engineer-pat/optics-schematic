"""Mechanics and figure furniture: translation stages, the dewar, annotations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from matplotlib.artist import Artist

from ..geometry import BBox, Vec2, global_to_local, nearest_point_on_bbox
from ..style import Style
from ._draw import Z_BODY, Z_GRID, Z_LEADER, arc, circle, double_arrow, line, rect
from .base import Component, TextSpec, register

__all__ = ["Annotation", "Dewar", "Stage"]


@register("stage")
@dataclass
class Stage(Component):
    """A translation stage: a body, a travel arrow and an axis letter.

    Parameters
    ----------
    axis:
        Axis letter drawn on the stage (``"X"``, ``"Y"``, ``"Z"``).
    travel_direction:
        ``"x"`` (default) draws the travel arrow along the stage's own long
        axis; ``"y"`` draws it across; ``"none"`` draws no arrow, for a stage
        whose travel is out of the drawing plane and would otherwise be
        claimed as an in-plane direction.  Rotate the stage itself to point
        the travel anywhere else.
    carries:
        Component ids this stage carries.  Used by the parts table, and drawn
        as a light outline in the draft style so a stacked assembly is
        checkable by eye.
    """

    size: tuple[float, float] = (70.0, 26.0)
    axis: str | None = None
    travel_direction: str = "x"
    carries: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.size = (float(self.size[0]), float(self.size[1]))
        direction = str(self.travel_direction).strip().lower()
        if direction not in ("x", "y", "none"):
            raise ValueError(
                f"stage {self.id!r}: travel_direction must be 'x', 'y' or 'none', "
                f"got {self.travel_direction!r}"
            )
        self.travel_direction = direction
        self._carried: BBox | None = None

    # -- links -------------------------------------------------------------
    def resolve_links(self, components: Mapping[str, Component]) -> None:
        boxes = []
        for cid in self.carries:
            comp = components.get(cid)
            if comp is None:
                raise KeyError(
                    f"stage {self.id!r}: unknown component id {cid!r} in 'carries'; "
                    f"known ids: {', '.join(sorted(components))}"
                )
            boxes.append(comp.extent())
        self._carried = BBox.union_all(boxes)

    def carried_extent(self) -> BBox | None:
        return self._carried

    # -- drawing -----------------------------------------------------------
    def _travel_span(self) -> tuple[Vec2, Vec2]:
        w, h = self.size
        if self.travel_direction == "x":
            return Vec2(-w * 0.36, 0.0), Vec2(w * 0.36, 0.0)
        return Vec2(0.0, -h * 0.32), Vec2(0.0, h * 0.32)

    def local_patches(self, style: Style) -> list[Artist]:
        w, h = self.size
        artists: list[Artist] = [
            rect(
                (-w / 2.0, -h / 2.0),
                w,
                h,
                style,
                face="stage",
                edge="housing",
                lw=style.lw_thin,
                alpha=0.35,
                zorder=Z_BODY - 1.0,
            )
        ]
        if self.travel_direction != "none":
            start, end = self._travel_span()
            artists.append(
                double_arrow(start, end, style, color="housing", lw=style.lw_thin, head=2.4)
            )
        return artists

    def draft_patches(self, style: Style) -> list[Artist]:
        """The carried-payload outline, drawn only in the draft style."""
        if self._carried is None:
            return []
        box = self._carried.expanded(3.0)
        corners = global_to_local(box.corners, self.pos, self.angle)
        xs = [float(p[0]) for p in corners]
        ys = [float(p[1]) for p in corners]
        return [
            line(
                [
                    (min(xs), min(ys)),
                    (max(xs), min(ys)),
                    (max(xs), max(ys)),
                    (min(xs), max(ys)),
                    (min(xs), min(ys)),
                ],
                style,
                color="stage",
                lw=style.lw_hairline,
                ls=(0, (2, 2)),
                zorder=Z_GRID + 0.2,
            )
        ]

    def local_texts(self, style: Style) -> list[TextSpec]:
        if not self.axis:
            return []
        w, h = self.size
        return [
            TextSpec(
                xy=(-w / 2.0 + 4.0, 0.0),
                text=str(self.axis),
                size_token="badge",
                color="text_muted",
                ha="left",
                va="center",
                weight="bold",
            )
        ]

    # -- geometry ----------------------------------------------------------
    def local_ports(self) -> dict[str, tuple[float, float]]:
        w, h = self.size
        return {
            "center": (0.0, 0.0),
            "in": (-w / 2.0, 0.0),
            "out": (w / 2.0, 0.0),
            "top": (0.0, h / 2.0),
            "bottom": (0.0, -h / 2.0),
        }

    def local_bbox(self) -> BBox:
        w, h = self.size
        return BBox(-w / 2.0, -h / 2.0, w / 2.0, h / 2.0)


@register("dewar")
@dataclass
class Dewar(Component):
    """A cryostat: a large circle with an optional window arc and mount line.

    Parameters
    ----------
    radius:
        Outer radius in mm.
    window:
        ``(centre_angle, span)`` in degrees for the entrance window arc, drawn
        as a heavier arc on the wall.  ``None`` draws no window.
    mount_line:
        Draw the internal cold-finger / mounting plate line.
    """

    radius: float = 60.0
    window: tuple[float, float] | None = (180.0, 60.0)
    mount_line: bool = True
    wall: float = 3.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.window is not None:
            self.window = (float(self.window[0]), float(self.window[1]))

    def local_patches(self, style: Style) -> list[Artist]:
        r = self.radius
        artists: list[Artist] = [
            circle(
                (0.0, 0.0),
                r,
                style,
                face="background",
                edge="housing",
                lw=style.lw_normal,
                zorder=Z_BODY - 1.5,
            ),
            circle(
                (0.0, 0.0),
                r - self.wall,
                style,
                face=None,
                edge="optic_body",
                lw=style.lw_hairline,
                zorder=Z_BODY - 1.4,
            ),
        ]
        if self.window is not None:
            centre, span = self.window
            artists.append(
                arc(
                    (0.0, 0.0),
                    2.0 * r,
                    2.0 * r,
                    style,
                    theta1=centre - span / 2.0,
                    theta2=centre + span / 2.0,
                    color="optic_face",
                    lw=style.lw_thick,
                    zorder=Z_BODY - 1.0,
                )
            )
        if self.mount_line:
            y = -r * 0.55
            half = (max(r**2 - y**2, 0.0)) ** 0.5 - self.wall
            artists.append(
                line(
                    [(-half, y), (half, y)],
                    style,
                    color="optic_body",
                    lw=style.lw_thin,
                    zorder=Z_BODY - 1.0,
                )
            )
        return artists

    def local_ports(self) -> dict[str, tuple[float, float]]:
        r = self.radius
        ports = {
            "center": (0.0, 0.0),
            "in": (-r, 0.0),
            "out": (r, 0.0),
            "top": (0.0, r),
            "bottom": (0.0, -r),
        }
        if self.window is not None:
            centre, _ = self.window
            v = Vec2(1.0, 0.0).rotated(centre) * r
            ports["window"] = (v.x, v.y)
        return ports

    def local_bbox(self) -> BBox:
        r = self.radius
        return BBox(-r, -r, r, r)


@register("annotation")
@dataclass
class Annotation(Component):
    """Free text that labels a *region* rather than a part.

    Give it ``targets`` (component ids) and it draws a bracket spanning them
    with a stem up to the text -- which is how the periscope pair gets called
    out as one thing.  A single ``target`` draws a plain leader instead.
    """

    text: str = ""
    target: str | None = None
    targets: list[str] = field(default_factory=list)
    bracket: bool = True
    tick: float = 2.5
    standoff: float = 6.0
    parts_table_include = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self._span: BBox | None = None
        if not self.text and self.label:
            self.text = self.label

    # -- links -------------------------------------------------------------
    def resolve_links(self, components: Mapping[str, Component]) -> None:
        ids = list(self.targets) or ([self.target] if self.target else [])
        boxes = []
        for cid in ids:
            comp = components.get(cid)
            if comp is None:
                raise KeyError(
                    f"annotation {self.id!r}: unknown component id {cid!r}; "
                    f"known ids: {', '.join(sorted(components))}"
                )
            boxes.append(comp.extent())
        self._span = BBox.union_all(boxes)

    # -- drawing -----------------------------------------------------------
    def local_patches(self, style: Style) -> list[Artist]:
        if self._span is None:
            return []
        anchor = Vec2.of(self.pos)
        span = self._span
        if not self.bracket or (self.target and not self.targets):
            end = nearest_point_on_bbox(span, anchor)
            return [self._leader([anchor, end], style)]

        # bracket on the side of the span that faces the text
        vertical = abs(anchor.x - span.center.x) >= abs(anchor.y - span.center.y)
        if vertical:
            x = span.x1 + self.standoff if anchor.x > span.center.x else span.x0 - self.standoff
            tick = self.tick if anchor.x > span.center.x else -self.tick
            ends = [Vec2(x, span.y0), Vec2(x, span.y1)]
            caps = [
                [Vec2(x, span.y0), Vec2(x - tick, span.y0)],
                [Vec2(x, span.y1), Vec2(x - tick, span.y1)],
            ]
            stem = [Vec2(x, span.center.y), anchor]
        else:
            y = span.y1 + self.standoff if anchor.y > span.center.y else span.y0 - self.standoff
            tick = self.tick if anchor.y > span.center.y else -self.tick
            ends = [Vec2(span.x0, y), Vec2(span.x1, y)]
            caps = [
                [Vec2(span.x0, y), Vec2(span.x0, y - tick)],
                [Vec2(span.x1, y), Vec2(span.x1, y - tick)],
            ]
            stem = [Vec2(span.center.x, y), anchor]
        return [self._leader(pts, style) for pts in (ends, *caps, stem)]

    def _leader(self, points: list[Vec2], style: Style) -> Artist:
        local = global_to_local(points, self.pos, self.angle)
        return line(
            [(float(x), float(y)) for x, y in local],
            style,
            color="leader",
            lw=style.lw_leader,
            zorder=Z_LEADER,
        )

    def local_texts(self, style: Style) -> list[TextSpec]:
        if not self.text:
            return []
        return [
            TextSpec(
                xy=(0.0, 0.0),
                text=self.text,
                size_token="annotation",
                color="text",
                ha="center",
                va="center",
                italic=True,
            )
        ]

    def label_lines(self, style: Style) -> list[tuple[str, str, str]]:
        return []

    def local_bbox(self) -> BBox:
        return BBox(-1.0, -1.0, 1.0, 1.0)
