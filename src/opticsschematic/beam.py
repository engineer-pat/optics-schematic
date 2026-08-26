"""Beams: a path through named components and explicit waypoints.

A path entry is either a component id (``"m3"``), a component port
(``"m3:reflect"``) or an explicit ``(x, y)`` waypoint in table millimetres.
Beams draw beneath components so the optics sit on top of them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from .components._draw import Z_BEAM
from .components.base import Component, TextSpec, UnknownPortError
from .geometry import Vec2, polyline, taper_polygon
from .style import Style

if TYPE_CHECKING:  # pragma: no cover
    pass

__all__ = ["Beam", "BeamRouteError", "LINE_STYLES"]

#: named dash patterns; ``dashed`` marks a conditional / flip-in branch
LINE_STYLES: dict[str, Any] = {
    "solid": "-",
    "dashed": "dashed",
    "dotted": ":",
    "dashdot": "-.",
}


class BeamRouteError(ValueError):
    """Raised when a beam path cannot be resolved to coordinates."""


def _suggest(name: str, options: Sequence[str], limit: int = 3) -> str:
    import difflib

    close = difflib.get_close_matches(name, list(options), n=limit, cutoff=0.5)
    return f" Did you mean {', '.join(repr(c) for c in close)}?" if close else ""


@dataclass
class Beam:
    """One drawn beam path.

    Parameters
    ----------
    path:
        Component ids, ``"id:port"`` references and/or explicit waypoints.
    color:
        A style colour token (``beam``, ``beam_weak``, ``accent``, ...).
    style:
        ``solid`` or ``dashed``.  Dashed marks a flip-in or otherwise
        conditional branch, so the distinction survives greyscale printing.
    width:
        Line width in points.  Defaults to the style's beam weight, or its
        weaker weight when ``color`` is ``beam_weak``.
    taper:
        ``(start_mm, end_mm)`` beam diameters; the beam is then drawn as a
        filled ribbon that widens along the path, which is how an expander's
        effect is made visible.
    """

    path: list[str | tuple[float, float]] = field(default_factory=list)
    id: str | None = None
    color: str = "beam"
    style: str = "solid"
    width: float | None = None
    label: str | None = None
    taper: tuple[float, float] | None = None
    zorder: float = Z_BEAM
    alpha: float | None = None

    def __post_init__(self) -> None:
        if self.style not in LINE_STYLES:
            raise ValueError(
                f"beam {self.id or '<unnamed>'!r}: unknown line style {self.style!r}; "
                f"expected one of {', '.join(sorted(LINE_STYLES))}"
            )
        if self.taper is not None:
            t = tuple(float(v) for v in self.taper)
            if len(t) != 2:
                raise ValueError(
                    f"beam {self.id or '<unnamed>'!r}: taper must be [start_mm, end_mm]"
                )
            self.taper = t

    # -- routing ----------------------------------------------------------
    def references(self) -> list[tuple[str, str | None]]:
        """The ``(component_id, port)`` pairs this path refers to, in order."""
        out: list[tuple[str, str | None]] = []
        for entry in self.path:
            if isinstance(entry, str):
                cid, _, port = entry.partition(":")
                out.append((cid.strip(), port.strip() or None))
        return out

    def resolve(self, components: Mapping[str, Component]) -> np.ndarray:
        """Resolve the path to an ``(n, 2)`` array of table coordinates."""
        pts: list[Vec2] = []
        for index, entry in enumerate(self.path):
            pts.append(self._resolve_entry(entry, index, components))
        if len(pts) < 2:
            raise BeamRouteError(
                f"beam {self.id or '<unnamed>'!r} needs at least two path points, got {len(pts)}"
            )
        return polyline(pts)

    def _resolve_entry(self, entry: Any, index: int, components: Mapping[str, Component]) -> Vec2:
        where = f"beam {self.id or '<unnamed>'!r} path[{index}]"
        if isinstance(entry, str):
            cid, _, port = entry.partition(":")
            cid = cid.strip()
            port = port.strip() or None
            comp = components.get(cid)
            if comp is None:
                raise BeamRouteError(
                    f"{where}: unknown component id {cid!r}." + _suggest(cid, list(components))
                )
            try:
                return comp.port(port)
            except UnknownPortError as exc:
                raise BeamRouteError(f"{where}: {exc}") from None
        if isinstance(entry, (tuple, list, np.ndarray)) and len(entry) == 2:
            try:
                return Vec2.of(entry)
            except (TypeError, ValueError) as exc:
                raise BeamRouteError(f"{where}: {exc}") from None
        raise BeamRouteError(
            f"{where}: expected a component id, an 'id:port' reference or an [x, y] "
            f"waypoint, got {entry!r}"
        )

    # -- drawing -----------------------------------------------------------
    def line_width(self, style: Style) -> float:
        if self.width is not None:
            return float(self.width)
        return style.lw_beam_weak if self.color == "beam_weak" else style.lw_beam

    def _linestyle(self, style: Style):
        if self.style == "dashed":
            return (0.0, tuple(style.dash_conditional))
        return LINE_STYLES[self.style]

    def artists(self, components: Mapping[str, Component], style: Style) -> list[Artist]:
        pts = self.resolve(components)
        color = style.color(self.color)
        if self.taper is not None:
            ring = taper_polygon(pts, self.taper[0], self.taper[1])
            return [
                Polygon(
                    ring,
                    closed=True,
                    facecolor=color,
                    edgecolor=color,
                    linewidth=style.lw_hairline,
                    alpha=self.alpha if self.alpha is not None else 0.9,
                    zorder=self.zorder,
                    joinstyle="round",
                )
            ]
        return [
            Line2D(
                pts[:, 0],
                pts[:, 1],
                color=color,
                linewidth=self.line_width(style),
                linestyle=self._linestyle(style),
                solid_capstyle="round",
                solid_joinstyle="round",
                dash_capstyle="butt",
                alpha=self.alpha,
                zorder=self.zorder,
            )
        ]

    def texts(self, components: Mapping[str, Component], style: Style) -> list[TextSpec]:
        """The beam's own label, placed alongside its longest segment."""
        if not self.label:
            return []
        pts = self.resolve(components)
        seg = np.diff(pts, axis=0)
        i = int(np.argmax(np.linalg.norm(seg, axis=1)))
        mid = (pts[i] + pts[i + 1]) / 2.0
        direction = Vec2.of(seg[i]).unit()
        offset = direction.perp() * 3.0
        return [
            TextSpec(
                xy=(float(mid[0] + offset.x), float(mid[1] + offset.y)),
                text=self.label,
                size_token="part",
                color=self.color,
                ha="center",
                va="center",
            )
        ]

    def extent_points(self, components: Mapping[str, Component]) -> np.ndarray:
        return self.resolve(components)
