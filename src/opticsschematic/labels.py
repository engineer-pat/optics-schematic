"""Label placement, automatic side selection and leader lines.

This is where most bench figures fail, so the placement is measured rather
than guessed: each label block is drawn once, its true bounding box is read
back from the renderer, and only then is it moved to the side with the most
free space.  A block that ends up far from its component grows a leader line;
a block with nowhere clean to go says so, by name, in a warning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

from .components._draw import Z_LEADER, Z_WARN
from .geometry import COMPASS, BBox, Vec2, nearest_point_on_bbox, segment_hits_bbox
from .style import Style

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.axes import Axes

    from .bench import Bench

__all__ = ["PlacedLabel", "anchor_offset", "place_labels"]

#: order auto-placement prefers when several sides are equally clear
PREFERENCE: tuple[str, ...] = ("E", "W", "N", "S", "NE", "SE", "NW", "SW")

#: standoffs auto-placement tries, as multiples of ``style.label_offset_mm``.
#: The near ring first; a label pushed onto an outer ring grows a leader.
RING_SCALES: tuple[float, ...] = (1.0, 2.2, 3.6, 5.2)

#: penalty weights, in units of square millimetres of overlap
_W_COMPONENT = 1.0
_W_LABEL = 1.5
_W_BEAM = 60.0


@dataclass
class PlacedLabel:
    """One drawn label block and where it ended up."""

    component_id: str
    box: BBox
    side: str | tuple[float, float]
    texts: list[Text] = field(default_factory=list)
    leader: bool = False


def anchor_offset(
    component_box: BBox, block: BBox, side: str, style: Style, standoff: float | None = None
) -> Vec2:
    """Where the centre of ``block`` goes, for a compass ``side``."""
    d = Vec2.of(COMPASS[side])
    if d.norm == 0.0:
        return component_box.center
    gap = style.label_offset_mm if standoff is None else standoff
    reach = component_box.support(d) + gap + block.support(d)
    return component_box.center + d * reach


def _beam_segments(bench: Bench) -> list[tuple[Vec2, Vec2]]:
    segments: list[tuple[Vec2, Vec2]] = []
    comps = bench.by_id
    for beam in bench.beams:
        pts = beam.resolve(comps)
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            segments.append((Vec2.of(a), Vec2.of(b)))
    return segments


def _penalty(
    candidate: BBox,
    component_id: str,
    bench: Bench,
    placed: list[PlacedLabel],
    segments: list[tuple[Vec2, Vec2]],
) -> float:
    """How badly a candidate label box collides with the rest of the figure."""
    score = 0.0
    for comp in bench.components:
        if comp.id == component_id:
            continue
        score += _W_COMPONENT * candidate.overlap_area(comp.extent())
    for label in placed:
        score += _W_LABEL * candidate.overlap_area(label.box)
    for a, b in segments:
        if segment_hits_bbox(a, b, candidate):
            score += _W_BEAM
    return score


def _choose_placement(
    component_box: BBox,
    block: BBox,
    component_id: str,
    bench: Bench,
    placed: list[PlacedLabel],
    segments: list[tuple[Vec2, Vec2]],
    style: Style,
) -> tuple[str, float, bool]:
    """Pick a side and a standoff.  The flag says the choice was forced.

    Candidates are tried ring by ring: all eight sides at the normal offset
    first, then further out.  Pushing a label out and letting it grow a leader
    is what a person does when the near ring is full, and it beats stacking
    two labels on top of each other.
    """
    best: tuple[float, int, int, str, float] | None = None
    for ring, scale in enumerate(RING_SCALES):
        standoff = style.label_offset_mm * scale
        for rank, side in enumerate(PREFERENCE):
            centre = anchor_offset(component_box, block, side, style, standoff)
            candidate = block.translated(centre.x - block.center.x, centre.y - block.center.y)
            score = _penalty(candidate, component_id, bench, placed, segments)
            if score <= 0.0:
                return side, standoff, False
            entry = (score, ring, rank, side, standoff)
            if best is None or entry < best:
                best = entry
    assert best is not None
    return best[3], best[4], True


def _measure(bench: Bench, ax: Axes, texts: list[Text]) -> BBox | None:
    fig = ax.get_figure()
    boxes = [b for b in (bench.text_bbox(fig, ax, t) for t in texts) if b is not None]
    return BBox.union_all(boxes)


def _shift(texts: list[Text], dx: float, dy: float) -> None:
    for text in texts:
        x, y = text.xy
        text.xy = (x + dx, y + dy)


def _draw_leader(bench: Bench, ax: Axes, style: Style, block: BBox, target: BBox) -> None:
    """A thin rule from the label block to the component it names."""
    start = nearest_point_on_bbox(block, target.center)
    end = nearest_point_on_bbox(target, block.center)
    gap = Vec2(end.x - start.x, end.y - start.y)
    if gap.norm < 1e-9:
        return
    step = gap.unit() * min(style.label_pad_mm, gap.norm / 3.0)
    ax.add_line(
        Line2D(
            [start.x + step.x, end.x - step.x],
            [start.y + step.y, end.y - step.y],
            color=style.color("leader"),
            linewidth=style.lw_leader,
            zorder=Z_LEADER,
            solid_capstyle="butt",
        )
    )


def place_labels(bench: Bench, ax: Axes, style: Style) -> list[PlacedLabel]:
    """Draw every component's label block, choosing sides and leaders."""
    segments = _beam_segments(bench)
    placed: list[PlacedLabel] = []

    for comp in bench.components:
        if comp.hide_label:
            continue
        lines = comp.label_lines(style)
        if not lines:
            continue

        box = comp.extent()
        # draw once at the component centre so the block can be measured, then
        # move it: text metrics are only knowable from the renderer
        texts = bench._draw_label_block(ax, style, box.center, lines, "center", "center")
        block = _measure(bench, ax, texts)
        if block is None:  # pragma: no cover - backend without a renderer
            continue

        side = comp.label_pos
        forced = False
        if isinstance(side, (tuple, list)):
            # measured from the component origin -- the point the user placed,
            # and the point the beam hits -- not from the drawn body's centre
            centre = comp.origin + Vec2(float(side[0]), float(side[1]))
        else:
            key = str(side).strip()
            standoff: float | None = None
            if key.lower() == "auto":
                key, standoff, forced = _choose_placement(
                    box, block, comp.id, bench, placed, segments, style
                )
            key = key.upper()
            if key not in COMPASS:
                raise ValueError(
                    f"component {comp.id!r}: unknown label_pos {comp.label_pos!r}; expected "
                    f"'auto', a compass point ({', '.join(sorted(COMPASS))}) or an "
                    f"[dx, dy] offset in mm"
                )
            centre = anchor_offset(box, block, key, style, standoff)
            side = key

        _shift(texts, centre.x - block.center.x, centre.y - block.center.y)
        block = block.translated(centre.x - block.center.x, centre.y - block.center.y)

        leader = block.gap_to(box) > style.leader_threshold
        if leader:
            _draw_leader(bench, ax, style, block, box)

        if forced:
            bench.warn_once(
                comp.id,
                f"label for {comp.id!r} ({comp.kind}): no clear space on any side, "
                f"even pushed out with a leader -- set label_pos explicitly to fix it",
            )
        placed.append(PlacedLabel(comp.id, block, side, texts, leader))
        bench._label_boxes[comp.id] = block

    if style.show_overlaps:
        _outline_collisions(bench, ax, style, placed)
    return placed


def _outline_collisions(bench: Bench, ax: Axes, style: Style, placed: list[PlacedLabel]) -> None:
    """Draft aid: ring any label block that has landed on something."""
    hot: set[str] = set()
    for i, label in enumerate(placed):
        for other in placed[i + 1 :]:
            if label.box.overlap_area(other.box) > 0:
                hot.update({label.component_id, other.component_id})
        for comp in bench.components:
            if comp.id != label.component_id and label.box.overlap_area(comp.extent()) > 0:
                hot.add(label.component_id)
    for label in placed:
        if label.component_id not in hot:
            continue
        pad = style.label_pad_mm
        ax.add_patch(
            Rectangle(
                (label.box.x0 - pad, label.box.y0 - pad),
                label.box.width + 2 * pad,
                label.box.height + 2 * pad,
                facecolor="none",
                edgecolor=style.color("warning"),
                linewidth=style.lw_thin,
                linestyle=(0, (2, 1.5)),
                zorder=Z_WARN,
            )
        )
