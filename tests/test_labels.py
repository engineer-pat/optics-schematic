"""Label placement: compass sides, automatic side choice, leaders, overlaps."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from opticsschematic import Beam, BeamStop, Bench, Mirror, Sample, Style  # noqa: E402
from opticsschematic.geometry import BBox, segment_hits_bbox  # noqa: E402
from opticsschematic.labels import PREFERENCE, anchor_offset, place_labels  # noqa: E402


def _render(bench: Bench, width_mm: float = 180.0, style: Style | None = None):
    fig, ax = bench.render(width_mm=width_mm, style=style)
    return fig, ax, dict(bench._label_boxes)


def test_compass_sides_put_the_block_where_asked():
    comps = [
        Mirror(id=f"m{i}", pos=(100.0 * i, 0.0), label=f"Mirror {i}", label_pos=side)
        for i, side in enumerate(("N", "S", "E", "W"))
    ]
    bench = Bench(components=comps)
    fig, _, boxes = _render(bench, 300.0)
    centres = {c.id: c.extent().center for c in comps}
    assert boxes["m0"].center.y > centres["m0"].y  # N
    assert boxes["m1"].center.y < centres["m1"].y  # S
    assert boxes["m2"].center.x > centres["m2"].x  # E
    assert boxes["m3"].center.x < centres["m3"].x  # W
    plt.close(fig)


def test_label_clears_the_component_by_the_style_offset():
    style = Style.publication(label_offset_mm=12.0)
    bench = Bench(components=[Mirror(id="m", pos=(0, 0), label="Mirror", label_pos="E")])
    fig, _, boxes = _render(bench, 180.0, style)
    gap = boxes["m"].gap_to(bench.component("m").extent())
    assert gap == pytest.approx(12.0, abs=0.6)
    plt.close(fig)


def test_explicit_offset_is_measured_from_the_component_centre():
    bench = Bench(
        components=[Mirror(id="m", pos=(50.0, 50.0), label="Mirror", label_pos=(40.0, -30.0))]
    )
    fig, _, boxes = _render(bench)
    centre = boxes["m"].center
    assert centre.x == pytest.approx(90.0, abs=0.5)
    assert centre.y == pytest.approx(20.0, abs=0.5)
    plt.close(fig)


def test_unknown_label_pos_is_reported_with_the_component_id():
    bench = Bench(components=[Mirror(id="m9", pos=(0, 0), label="Mirror", label_pos="NNE")])
    with pytest.raises(ValueError) as exc:
        bench.render(width_mm=180.0)
    assert "m9" in str(exc.value)
    assert "NNE" in str(exc.value)


def test_hide_label_draws_nothing_but_keeps_the_component():
    bench = Bench(components=[Mirror(id="m", pos=(0, 0), label="Mirror", hide_label=True)])
    fig, ax, boxes = _render(bench)
    assert boxes == {}
    assert "Mirror" not in [t.get_text() for t in ax.texts]
    plt.close(fig)


# -- automatic placement -----------------------------------------------------


def test_auto_keeps_the_label_off_the_beam():
    """A mirror with a beam running east of it must not be labelled east."""
    bench = Bench(
        components=[Mirror(id="m", pos=(0.0, 0.0), label="Fold mirror", part="PF10-03-P01")],
        beams=[Beam(id="b", path=[(0.0, 0.0), (200.0, 0.0)])],
    )
    fig, _, boxes = _render(bench)
    assert not segment_hits_bbox((0.0, 0.0), (200.0, 0.0), boxes["m"])
    plt.close(fig)


def test_auto_avoids_a_neighbouring_component():
    bench = Bench(
        components=[
            Mirror(id="m", pos=(0.0, 0.0), label="Fold mirror"),
            BeamStop(id="wall", pos=(14.0, -60.0), size=(200.0, 100.0), hide_label=True),
        ]
    )
    fig, _, boxes = _render(bench, 250.0)
    assert boxes["m"].overlap_area(bench.component("wall").extent()) == 0.0
    plt.close(fig)


def test_auto_labels_do_not_collide_with_each_other():
    comps = [
        Mirror(id=f"m{i}", pos=(0.0, 40.0 * i), label=f"Mirror number {i}", part="PF10-03-P01")
        for i in range(4)
    ]
    bench = Bench(components=comps)
    fig, _, boxes = _render(bench, 200.0)
    ids = sorted(boxes)
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            assert boxes[a].overlap_area(boxes[b]) == 0.0
    plt.close(fig)


def test_auto_warns_by_name_when_no_side_is_clear():
    """A part buried inside a large body has nowhere clean to go."""
    bench = Bench(
        components=[
            Sample(id="roic", pos=(0.0, 0.0), label="ROIC"),
            BeamStop(id="cage", pos=(-150.0, 0.0), size=(300.0, 300.0), hide_label=True),
        ]
    )
    with pytest.warns(UserWarning, match="roic"):
        fig, _ = bench.render(width_mm=180.0)
    plt.close(fig)


def test_placement_warning_is_emitted_once_per_render():
    bench = Bench(
        components=[
            Sample(id="roic", pos=(0.0, 0.0), label="ROIC"),
            BeamStop(id="cage", pos=(-150.0, 0.0), size=(300.0, 300.0), hide_label=True),
        ]
    )
    with pytest.warns(UserWarning) as caught:
        fig, _ = bench.render(width_mm=180.0)
    plt.close(fig)
    assert sum("roic" in str(w.message) for w in caught) == 1


def test_preference_order_is_used_when_everything_is_clear():
    bench = Bench(components=[Mirror(id="m", pos=(0, 0), label="Mirror")])
    fig, _, boxes = _render(bench)
    assert boxes["m"].center.x > 0.0  # 'E' is first in the preference order
    assert PREFERENCE[0] == "E"
    plt.close(fig)


# -- leader lines ------------------------------------------------------------


def test_leader_is_drawn_only_beyond_the_threshold():
    near = Bench(components=[Mirror(id="m", pos=(0, 0), label="Mirror", label_pos=(9.0, 0.0))])
    far = Bench(components=[Mirror(id="m", pos=(0, 0), label="Mirror", label_pos=(70.0, 0.0))])
    style = Style.publication(leader_threshold=8.0)

    counts, gaps = [], []
    for bench in (near, far):
        fig, ax = bench.render(width_mm=200.0, style=style)
        counts.append(len(ax.lines))
        gaps.append(bench._label_boxes["m"].gap_to(bench.component("m").extent()))
        plt.close(fig)
    assert gaps[0] < style.leader_threshold < gaps[1]
    assert counts[1] == counts[0] + 1


def test_leader_runs_between_the_block_and_the_component():
    bench = Bench(
        components=[Mirror(id="m", pos=(0.0, 0.0), label="Mirror", label_pos=(80.0, 0.0))]
    )
    fig, ax = bench.render(width_mm=200.0)
    leader = ax.lines[-1]
    xs = leader.get_xdata()
    assert min(xs) > bench.component("m").extent().x1
    assert max(xs) < bench._label_boxes["m"].x1
    plt.close(fig)


def test_leader_sits_below_the_beams():
    bench = Bench(
        components=[Mirror(id="m", pos=(0.0, 0.0), label="Mirror", label_pos=(80.0, 0.0))],
        beams=[Beam(id="b", path=[(-50.0, 0.0), (0.0, 0.0)])],
    )
    fig, ax = bench.render(width_mm=200.0)
    beam_z = max(line.get_zorder() for line in ax.lines[:1])
    leader_z = ax.lines[-1].get_zorder()
    assert leader_z < beam_z
    plt.close(fig)


# -- overlap reporting -------------------------------------------------------


def test_check_overlaps_finds_a_label_on_a_component():
    bench = Bench(
        components=[
            Sample(id="roic", pos=(0.0, 0.0), label="ROIC"),
            BeamStop(id="cage", pos=(-150.0, 0.0), size=(300.0, 300.0), hide_label=True),
        ]
    )
    with pytest.warns(UserWarning):
        found = bench.check_overlaps(width_mm=180.0)
    assert any(r["a"] == "roic" and r["b"] == "cage" for r in found)
    assert all(r["area_mm2"] > 0 for r in found)


def test_check_overlaps_is_empty_for_a_clean_bench():
    bench = Bench(
        components=[
            Mirror(id="m1", pos=(0.0, 0.0), label="Mirror one"),
            Mirror(id="m2", pos=(0.0, 120.0), label="Mirror two"),
        ]
    )
    assert bench.check_overlaps(width_mm=200.0) == []


def test_draft_style_rings_the_offending_label():
    bench = Bench(
        components=[
            Sample(id="roic", pos=(0.0, 0.0), label="ROIC"),
            BeamStop(id="cage", pos=(-150.0, 0.0), size=(300.0, 300.0), hide_label=True),
        ]
    )
    with pytest.warns(UserWarning):
        plain, ax_plain = bench.render(width_mm=180.0, style=Style.publication())
        draft, ax_draft = bench.render(width_mm=180.0, style=Style.draft())
    assert len(ax_draft.patches) > len(ax_plain.patches)
    plt.close(plain)
    plt.close(draft)


# -- geometry helper ---------------------------------------------------------


def test_anchor_offset_clears_both_boxes():
    comp = BBox(-10.0, -10.0, 10.0, 10.0)
    block = BBox(-20.0, -3.0, 20.0, 3.0)
    style = Style.publication(label_offset_mm=7.0)
    east = anchor_offset(comp, block, "E", style)
    assert east.x == pytest.approx(10.0 + 7.0 + 20.0)
    assert east.y == pytest.approx(0.0)
    north = anchor_offset(comp, block, "N", style)
    assert north.y == pytest.approx(10.0 + 7.0 + 3.0)


def test_place_labels_returns_what_it_placed():
    bench = Bench(components=[Mirror(id="m", pos=(0, 0), label="Mirror")])
    fig, ax = bench.render(width_mm=180.0)
    bench._label_boxes = {}
    placed = place_labels(bench, ax, bench.style)
    assert [p.component_id for p in placed] == ["m"]
    assert placed[0].side in PREFERENCE
    plt.close(fig)
