"""Instrument enclosures: the laser, the OPG and the cables between them."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from matplotlib.artist import Artist

from ..geometry import BBox, Vec2, global_to_local, nearest_point_on_bbox
from ..style import Style
from ._draw import Z_BODY, line, rect
from .base import Component, TextSpec, register

__all__ = ["Box", "Umbilical"]


@register("box")
@dataclass
class Box(Component):
    """A boxed instrument, captioned from the inside.

    A box carries its own name (``title``/``subtitle``) inside the enclosure,
    so it does not also draw an external label block unless ``label`` is set
    explicitly.  When no ``subtitle`` is given the catalogue number is used,
    which keeps the figure and the parts table saying the same thing.

    Parameters
    ----------
    size:
        ``(width, height)`` in mm.
    title / subtitle:
        Text drawn inside the enclosure.
    """

    size: tuple[float, float] = (120.0, 55.0)
    title: str | None = None
    subtitle: str | None = None
    corner: float = 1.5

    def __post_init__(self) -> None:
        super().__post_init__()
        self.size = (float(self.size[0]), float(self.size[1]))

    # -- drawing -----------------------------------------------------------
    def local_patches(self, style: Style) -> list[Artist]:
        w, h = self.size
        return [
            rect(
                (-w / 2.0, -h / 2.0),
                w,
                h,
                style,
                face="substrate",
                edge="housing",
                lw=style.lw_normal,
                radius=self.corner or None,
                zorder=Z_BODY,
            )
        ]

    def inside_lines(self) -> list[tuple[str, str]]:
        """``(text, size token)`` rows drawn inside the enclosure."""
        rows: list[tuple[str, str]] = []
        if self.title:
            rows.append((self.title, "label"))
        second = self.subtitle or self.part
        if second:
            rows.append((second, "part"))
        return rows

    def local_texts(self, style: Style) -> list[TextSpec]:
        rows = self.inside_lines()
        if not rows:
            return []
        sizes = [style.fs_label if tok == "label" else style.fs_part for _, tok in rows]
        heights = [s * style.label_line_spacing for s in sizes]
        top = sum(heights) / 2.0
        specs: list[TextSpec] = []
        y = top
        for (text, token), h in zip(rows, heights, strict=True):
            specs.append(
                TextSpec(
                    xy=(0.0, 0.0),
                    offset_pt=(0.0, y),
                    text=text,
                    size_token=token,
                    color="text" if token == "label" else "text_muted",
                    ha="center",
                    va="top",
                )
            )
            y -= h
        return specs

    def label_lines(self, style: Style) -> list[tuple[str, str, str]]:
        if self.label:
            return super().label_lines(style)
        return []

    # -- geometry ----------------------------------------------------------
    def local_ports(self) -> dict[str, tuple[float, float]]:
        w, h = self.size
        return {
            "center": (0.0, 0.0),
            "in": (-w / 2.0, 0.0),
            "out": (w / 2.0, 0.0),
            "left": (-w / 2.0, 0.0),
            "right": (w / 2.0, 0.0),
            "top": (0.0, h / 2.0),
            "bottom": (0.0, -h / 2.0),
        }

    def local_bbox(self) -> BBox:
        w, h = self.size
        return BBox(-w / 2.0, -h / 2.0, w / 2.0, h / 2.0)


@register("umbilical")
@dataclass
class Umbilical(Component):
    """A double-line cable run between two instruments.

    ``connect`` names the two components; the endpoints are resolved against
    their bounding boxes at render time, so moving either box moves the cable.
    """

    connect: list[str] = field(default_factory=list)
    gap: float = 1.6
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    parts_table_include = False
    #: the route comes from the two boxes, so no explicit position is needed
    requires_pos = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self._route: list[Vec2] = []
        if len(self.connect) != 2:
            raise ValueError(
                f"umbilical {self.id!r}: 'connect' needs exactly two component ids, "
                f"got {self.connect!r}"
            )

    # -- links -------------------------------------------------------------
    def resolve_links(self, components: Mapping[str, Component]) -> None:
        ends: list[Vec2] = []
        boxes: list[BBox] = []
        for cid in self.connect:
            comp = components.get(cid)
            if comp is None:
                raise KeyError(
                    f"umbilical {self.id!r}: unknown component id {cid!r}; "
                    f"known ids: {', '.join(sorted(components))}"
                )
            boxes.append(comp.extent())
        mids = [b.center for b in boxes]
        via = [Vec2.of(p) for p in self.waypoints]
        ends.append(nearest_point_on_bbox(boxes[0], via[0] if via else mids[1]))
        ends.append(nearest_point_on_bbox(boxes[-1], via[-1] if via else mids[0]))
        self._route = [ends[0], *via, ends[1]]

    def _local_route(self) -> np.ndarray:
        if not self._route:
            return np.zeros((0, 2), dtype=float)
        return global_to_local(self._route, self.pos, self.angle)

    # -- drawing -----------------------------------------------------------
    def local_patches(self, style: Style) -> list[Artist]:
        pts = self._local_route()
        if len(pts) < 2:
            return []
        direction = Vec2.of(pts[-1] - pts[0]).unit()
        offset = direction.perp() * (self.gap / 2.0)
        return [
            line(
                [(x + sign * offset.x, y + sign * offset.y) for x, y in pts],
                style,
                color="housing",
                lw=style.lw_thin,
                zorder=Z_BODY - 0.5,
            )
            for sign in (1.0, -1.0)
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        pts = self._local_route()
        ports = {"center": (0.0, 0.0), "in": (0.0, 0.0), "out": (0.0, 0.0)}
        if len(pts) >= 2:
            ports["in"] = (float(pts[0][0]), float(pts[0][1]))
            ports["out"] = (float(pts[-1][0]), float(pts[-1][1]))
        return ports

    def local_bbox(self) -> BBox:
        pts = self._local_route()
        if len(pts) < 2:
            return BBox(0.0, 0.0, 0.0, 0.0)
        return BBox.from_points(pts).expanded(self.gap)
