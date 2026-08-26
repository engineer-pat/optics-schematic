"""Small artist factories shared by the component library.

These exist so component code reads as geometry rather than as matplotlib
boilerplate, and so every artist resolves its colours through style tokens.
All coordinates passed here are *local* component coordinates.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path

from ..geometry import PointLike, Vec2
from ..style import Style

__all__ = [
    "Z_BEAM",
    "Z_BEAM_OVER",
    "Z_BODY",
    "Z_FACE",
    "Z_GRID",
    "Z_LEADER",
    "Z_TEXT",
    "Z_WARN",
    "arc",
    "arrow",
    "circle",
    "curve",
    "curved_arrow",
    "double_arrow",
    "hatched_rect",
    "line",
    "poly",
    "rect",
    "wedge",
]

# Drawing order: beams sit under components, labels over everything.
Z_GRID = 0.4
Z_LEADER = 1.5
Z_BEAM = 2.0
Z_BEAM_OVER = 2.6
Z_BODY = 4.0
Z_FACE = 5.0
Z_TEXT = 6.0
Z_WARN = 8.0


def _pts(points: Iterable[PointLike]) -> list[tuple[float, float]]:
    return [tuple(Vec2.of(p)) for p in points]


def rect(
    xy: tuple[float, float],
    width: float,
    height: float,
    style: Style,
    face: str | None = "substrate",
    edge: str | None = "optic_body",
    lw: float | None = None,
    ls: str = "-",
    zorder: float = Z_BODY,
    alpha: float | None = None,
    radius: float | None = None,
    **kw,
):
    """A rectangle with its lower-left corner at ``xy`` (optionally rounded)."""
    kwargs = {
        "facecolor": "none" if face is None else style.color(face),
        "edgecolor": "none" if edge is None else style.color(edge),
        "linewidth": style.lw_thin if lw is None else lw,
        "linestyle": ls,
        "zorder": zorder,
        "joinstyle": "miter",
    }
    if alpha is not None:
        kwargs["alpha"] = alpha
    kwargs.update(kw)
    if radius:
        from matplotlib.patches import FancyBboxPatch

        kwargs.pop("joinstyle", None)
        return FancyBboxPatch(
            (xy[0] + radius, xy[1] + radius),
            width - 2 * radius,
            height - 2 * radius,
            boxstyle=f"round,pad={radius}",
            **kwargs,
        )
    return Rectangle(xy, width, height, **kwargs)


def hatched_rect(
    xy: tuple[float, float],
    width: float,
    height: float,
    style: Style,
    hatch: str = "///",
    face: str | None = None,
    edge: str = "optic_body",
    lw: float | None = None,
    zorder: float = Z_BODY,
    hatch_color: str | None = None,
    **kw,
):
    patch = rect(xy, width, height, style, face=face, edge=edge, lw=lw, zorder=zorder, **kw)
    patch.set_hatch(hatch)
    if hasattr(patch, "set_hatch_linewidth"):  # matplotlib >= 3.10
        patch.set_hatch_linewidth(style.lw_hairline)
    patch.set_edgecolor(style.color(hatch_color or edge))
    return patch


def line(
    points: Sequence[PointLike],
    style: Style,
    color: str = "optic_face",
    lw: float | None = None,
    ls: str | tuple = "-",
    zorder: float = Z_FACE,
    capstyle: str = "butt",
    **kw,
) -> Line2D:
    pts = _pts(points)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ln = Line2D(
        xs,
        ys,
        color=style.color(color),
        linewidth=style.lw_normal if lw is None else lw,
        linestyle=ls,
        zorder=zorder,
        solid_capstyle=capstyle,
        dash_capstyle="butt",
        **kw,
    )
    return ln


def poly(
    points: Sequence[PointLike],
    style: Style,
    face: str | None = "substrate",
    edge: str | None = "optic_body",
    lw: float | None = None,
    ls: str = "-",
    zorder: float = Z_BODY,
    closed: bool = True,
    alpha: float | None = None,
    **kw,
) -> Polygon:
    kwargs = {
        "closed": closed,
        "facecolor": "none" if face is None else style.color(face),
        "edgecolor": "none" if edge is None else style.color(edge),
        "linewidth": style.lw_thin if lw is None else lw,
        "linestyle": ls,
        "zorder": zorder,
        "joinstyle": "miter",
    }
    if alpha is not None:
        kwargs["alpha"] = alpha
    kwargs.update(kw)
    return Polygon(_pts(points), **kwargs)


def circle(
    xy: PointLike,
    radius: float,
    style: Style,
    face: str | None = "substrate",
    edge: str | None = "optic_body",
    lw: float | None = None,
    ls: str = "-",
    zorder: float = Z_BODY,
    alpha: float | None = None,
    **kw,
) -> Circle:
    kwargs = {
        "facecolor": "none" if face is None else style.color(face),
        "edgecolor": "none" if edge is None else style.color(edge),
        "linewidth": style.lw_thin if lw is None else lw,
        "linestyle": ls,
        "zorder": zorder,
    }
    if alpha is not None:
        kwargs["alpha"] = alpha
    kwargs.update(kw)
    return Circle(tuple(Vec2.of(xy)), radius, **kwargs)


def wedge(
    xy: PointLike,
    radius: float,
    theta1: float,
    theta2: float,
    style: Style,
    face: str | None = "substrate",
    edge: str | None = "optic_body",
    lw: float | None = None,
    zorder: float = Z_BODY,
    width: float | None = None,
    **kw,
) -> Wedge:
    return Wedge(
        tuple(Vec2.of(xy)),
        radius,
        theta1,
        theta2,
        width=width,
        facecolor="none" if face is None else style.color(face),
        edgecolor="none" if edge is None else style.color(edge),
        linewidth=style.lw_thin if lw is None else lw,
        zorder=zorder,
        **kw,
    )


def arc(
    xy: PointLike,
    width: float,
    height: float,
    style: Style,
    theta1: float = 0.0,
    theta2: float = 360.0,
    color: str = "optic_body",
    lw: float | None = None,
    ls: str = "-",
    zorder: float = Z_BODY,
    **kw,
) -> Arc:
    return Arc(
        tuple(Vec2.of(xy)),
        width,
        height,
        angle=0.0,
        theta1=theta1,
        theta2=theta2,
        edgecolor=style.color(color),
        linewidth=style.lw_thin if lw is None else lw,
        linestyle=ls,
        zorder=zorder,
        **kw,
    )


def curve(
    points: Sequence[PointLike],
    style: Style,
    face: str | None = None,
    edge: str | None = "optic_body",
    lw: float | None = None,
    zorder: float = Z_BODY,
    closed: bool = False,
    **kw,
) -> PathPatch:
    """A cubic-Bezier path: ``points`` is start plus groups of three."""
    pts = _pts(points)
    if (len(pts) - 1) % 3 != 0:
        raise ValueError("a cubic path needs 1 + 3n points")
    codes = [Path.MOVETO] + [Path.CURVE4] * (len(pts) - 1)
    if closed:
        pts = [*pts, pts[0]]
        codes = [*codes, Path.CLOSEPOLY]
    return PathPatch(
        Path(pts, codes),
        facecolor="none" if face is None else style.color(face),
        edgecolor="none" if edge is None else style.color(edge),
        linewidth=style.lw_thin if lw is None else lw,
        zorder=zorder,
        **kw,
    )


def arrow(
    start: PointLike,
    end: PointLike,
    style: Style,
    color: str = "optic_body",
    lw: float | None = None,
    zorder: float = Z_BODY,
    head: float = 2.2,
    ls: str = "-",
    **kw,
) -> FancyArrowPatch:
    return FancyArrowPatch(
        tuple(Vec2.of(start)),
        tuple(Vec2.of(end)),
        arrowstyle=f"-|>,head_length={head},head_width={head * 0.5}",
        mutation_scale=1.0,
        shrinkA=0.0,
        shrinkB=0.0,
        color=style.color(color),
        linewidth=style.lw_thin if lw is None else lw,
        linestyle=ls,
        zorder=zorder,
        **kw,
    )


def double_arrow(
    start: PointLike,
    end: PointLike,
    style: Style,
    color: str = "stage",
    lw: float | None = None,
    zorder: float = Z_BODY,
    head: float = 2.2,
    **kw,
) -> FancyArrowPatch:
    return FancyArrowPatch(
        tuple(Vec2.of(start)),
        tuple(Vec2.of(end)),
        arrowstyle=f"<|-|>,head_length={head},head_width={head * 0.5}",
        mutation_scale=1.0,
        shrinkA=0.0,
        shrinkB=0.0,
        color=style.color(color),
        linewidth=style.lw_thin if lw is None else lw,
        zorder=zorder,
        **kw,
    )


def curved_arrow(
    start: PointLike,
    end: PointLike,
    style: Style,
    rad: float = 0.45,
    color: str = "optic_body",
    lw: float | None = None,
    zorder: float = Z_BODY,
    head: float = 1.8,
    double: bool = False,
    **kw,
) -> FancyArrowPatch:
    """A bowed arrow, used for rotation and flip-mount indicators."""
    astyle = "<|-|>" if double else "-|>"
    return FancyArrowPatch(
        tuple(Vec2.of(start)),
        tuple(Vec2.of(end)),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"{astyle},head_length={head},head_width={head * 0.5}",
        mutation_scale=1.0,
        shrinkA=0.0,
        shrinkB=0.0,
        color=style.color(color),
        linewidth=style.lw_hairline if lw is None else lw,
        zorder=zorder,
        **kw,
    )
