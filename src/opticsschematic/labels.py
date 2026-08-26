"""Label placement.

Stage-1 version: compass points and explicit offsets.  Automatic placement,
leader lines and overlap reporting are added with the label system.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .geometry import COMPASS, BBox, Vec2
from .style import Style

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.axes import Axes

    from .bench import Bench

__all__ = ["place_labels", "anchor_for"]


def _align(direction: tuple[float, float]) -> tuple[str, str]:
    dx, dy = direction
    ha = "left" if dx > 0.2 else "right" if dx < -0.2 else "center"
    va = "bottom" if dy > 0.2 else "top" if dy < -0.2 else "center"
    return ha, va


def anchor_for(
    extent: BBox, label_pos: str | tuple[float, float], style: Style
) -> tuple[Vec2, str, str]:
    """Where a label block goes, and how it aligns, for one component."""
    center = extent.center
    if isinstance(label_pos, (tuple, list)):
        dx, dy = float(label_pos[0]), float(label_pos[1])
        direction = (dx, dy)
        norm = (dx**2 + dy**2) ** 0.5
        if norm:
            direction = (dx / norm, dy / norm)
        ha, va = _align(direction)
        return center + Vec2(dx, dy), ha, va

    key = str(label_pos).strip().upper()
    if key not in COMPASS:
        raise ValueError(
            f"unknown label_pos {label_pos!r}; expected a compass point "
            f"({', '.join(sorted(COMPASS))}), an [dx, dy] offset in mm, or 'auto'"
        )
    d = COMPASS[key]
    edge = Vec2(
        center.x + d[0] * extent.width / 2.0,
        center.y + d[1] * extent.height / 2.0,
    )
    anchor = edge + Vec2(d[0] * style.label_offset_mm, d[1] * style.label_offset_mm)
    ha, va = _align(d)
    if key == "C":
        ha, va = "center", "center"
    return anchor, ha, va


def place_labels(bench: Bench, ax: Axes, style: Style) -> None:
    """Draw every component's label block and record its bounding box."""
    for comp in bench.components:
        if comp.hide_label:
            continue
        lines = comp.label_lines(style)
        if not lines:
            continue
        label_pos = comp.label_pos
        if label_pos == "auto":
            label_pos = "E"
        anchor, ha, va = anchor_for(comp.extent(), label_pos, style)
        texts = bench._draw_label_block(ax, style, anchor, lines, ha, va)
        boxes = [
            b for b in (bench.text_bbox(ax.get_figure(), ax, t) for t in texts) if b is not None
        ]
        box = BBox.union_all(boxes)
        if box is not None:
            bench._label_boxes[comp.id] = box
