"""Compound components: expanders, wedges, boxes, stages, dewars, annotations."""

from __future__ import annotations

import pytest

from opticsschematic import (
    Annotation,
    BeamExpander,
    Box,
    Dewar,
    Mirror,
    Stage,
    Umbilical,
    WedgePlate,
)
from opticsschematic.style import Style

STYLE = Style.publication()


# -- wedge plate -------------------------------------------------------------


def test_wedge_faces_are_not_parallel():
    wedge = WedgePlate(id="w", pos=(0, 0), diameter=25.4, thickness=5.0, wedge_deg=9.0)
    top, bottom = wedge._back_offsets()
    assert top != pytest.approx(bottom)
    assert top < wedge.thickness < bottom


def test_wedge_reflection_ports_are_distinct_surfaces():
    wedge = WedgePlate(id="w", pos=(100.0, 50.0))
    r1, r2 = wedge.port("r1"), wedge.port("r2")
    assert tuple(r1) == pytest.approx((100.0, 50.0))
    assert r2.x > r1.x
    assert tuple(wedge.port("out")) == pytest.approx(tuple(r2))


def test_zero_wedge_angle_still_draws():
    flat = WedgePlate(id="w", pos=(0, 0), wedge_deg=0.0)
    top, bottom = flat._back_offsets()
    assert top == pytest.approx(bottom)
    assert flat.local_patches(STYLE)


# -- beam expander -----------------------------------------------------------


def test_expander_ports_span_its_length():
    gbe = BeamExpander(id="g", pos=(10.0, 20.0), length=62.0)
    assert tuple(gbe.port("in")) == pytest.approx((10.0, 20.0))
    assert tuple(gbe.port("out")) == pytest.approx((72.0, 20.0))


def test_expander_ports_follow_rotation():
    gbe = BeamExpander(id="g", pos=(0.0, 0.0), length=50.0, angle=90.0)
    assert tuple(gbe.port("out")) == pytest.approx((0.0, 50.0), abs=1e-9)


def test_expander_badge_formats_a_bare_number():
    assert BeamExpander(id="g", magnification=5).local_texts(STYLE)[0].text == "5x"
    assert BeamExpander(id="g", magnification=2.0).local_texts(STYLE)[0].text == "2x"
    assert BeamExpander(id="g", magnification="5x").local_texts(STYLE)[0].text == "5x"
    assert BeamExpander(id="g").local_texts(STYLE) == []


def test_expander_draws_both_elements_inside_the_housing():
    gbe = BeamExpander(id="g", pos=(0, 0))
    # two housing sections plus the negative and positive elements
    assert len(gbe.local_patches(STYLE)) >= 4


# -- instrument boxes --------------------------------------------------------


def test_box_captions_itself_and_suppresses_the_outside_label():
    box = Box(id="opg", pos=(0, 0), title="Optical Parametric Generator", part="Ekspla PG400")
    assert box.label_lines(STYLE) == []
    assert [spec.text for spec in box.local_texts(STYLE)] == [
        "Optical Parametric Generator",
        "Ekspla PG400",
    ]


def test_box_inside_caption_is_offset_in_points_not_millimetres():
    box = Box(id="b", pos=(0, 0), title="A", subtitle="B")
    specs = box.local_texts(STYLE)
    assert all(spec.xy == (0.0, 0.0) for spec in specs)
    assert specs[0].offset_pt[1] > specs[1].offset_pt[1]


def test_box_keeps_an_explicit_outside_label():
    box = Box(id="b", pos=(0, 0), title="Laser", label="Pump laser")
    assert [line[0] for line in box.label_lines(STYLE)] == ["Pump laser"]


# -- umbilical ---------------------------------------------------------------


@pytest.fixture
def two_boxes() -> dict[str, Box]:
    return {
        "a": Box(id="a", pos=(0.0, 100.0), size=(100.0, 40.0)),
        "b": Box(id="b", pos=(0.0, 0.0), size=(100.0, 40.0)),
    }


def test_umbilical_lands_on_the_facing_edges(two_boxes):
    cable = Umbilical(id="u", connect=["a", "b"])
    cable.resolve_links(two_boxes)
    start, end = cable._route
    assert start.y == pytest.approx(80.0)  # bottom edge of the upper box
    assert end.y == pytest.approx(20.0)  # top edge of the lower box
    assert len(cable.local_patches(STYLE)) == 2  # a double line


def test_umbilical_follows_its_boxes(two_boxes):
    cable = Umbilical(id="u", connect=["a", "b"])
    cable.resolve_links(two_boxes)
    before = cable._route[0].y
    two_boxes["a"].pos = (0.0, 200.0)
    cable.resolve_links(two_boxes)
    assert cable._route[0].y > before


def test_umbilical_needs_exactly_two_ids():
    with pytest.raises(ValueError, match="exactly two component ids"):
        Umbilical(id="u", connect=["a"])


def test_umbilical_unknown_id_names_the_offender(two_boxes):
    cable = Umbilical(id="u", connect=["a", "nope"])
    with pytest.raises(KeyError, match="nope"):
        cable.resolve_links(two_boxes)


def test_umbilical_is_left_out_of_the_parts_table():
    assert Umbilical.parts_table_include is False
    assert Annotation.parts_table_include is False


# -- stages ------------------------------------------------------------------


def test_stage_carried_outline_covers_its_payload():
    comps = {
        "m": Mirror(id="m", pos=(0.0, 0.0)),
        "l": Mirror(id="l", pos=(60.0, 0.0)),
    }
    stage = Stage(id="s", pos=(30.0, -20.0), carries=["m", "l"])
    stage.resolve_links(comps)
    box = stage.carried_extent()
    assert box is not None
    assert box.x0 <= comps["m"].extent().x0
    assert box.x1 >= comps["l"].extent().x1
    assert stage.draft_patches(STYLE)


def test_stage_without_payload_draws_no_outline():
    stage = Stage(id="s", pos=(0, 0))
    stage.resolve_links({})
    assert stage.carried_extent() is None
    assert stage.draft_patches(STYLE) == []


def test_stage_unknown_payload_id_names_the_offender():
    stage = Stage(id="s", pos=(0, 0), carries=["ghost"])
    with pytest.raises(KeyError, match="ghost"):
        stage.resolve_links({})


def test_stage_travel_direction_is_validated():
    with pytest.raises(ValueError, match="travel_direction must be"):
        Stage(id="s", pos=(0, 0), travel_direction="diagonal")


def test_stage_travel_none_draws_no_arrow():
    """A stage whose travel is out of the drawing plane must not claim one."""
    with_arrow = Stage(id="s", pos=(0, 0)).local_patches(STYLE)
    without = Stage(id="s", pos=(0, 0), travel_direction="none").local_patches(STYLE)
    assert len(without) == len(with_arrow) - 1


def test_stage_axis_letter_is_drawn():
    assert Stage(id="s", pos=(0, 0), axis="X").local_texts(STYLE)[0].text == "X"
    assert Stage(id="s", pos=(0, 0)).local_texts(STYLE) == []


# -- dewar -------------------------------------------------------------------


def test_dewar_window_port_sits_on_the_wall():
    dewar = Dewar(id="d", pos=(100.0, 100.0), radius=50.0, window=(180.0, 60.0))
    assert tuple(dewar.port("window")) == pytest.approx((50.0, 100.0))
    assert tuple(dewar.port("top")) == pytest.approx((100.0, 150.0))


def test_dewar_without_a_window_has_no_window_port():
    dewar = Dewar(id="d", pos=(0, 0), window=None)
    with pytest.raises(KeyError, match="window"):
        dewar.port("window")


# -- annotations -------------------------------------------------------------


def test_annotation_brackets_the_span_of_its_targets():
    comps = {
        "a": Mirror(id="a", pos=(100.0, 100.0)),
        "b": Mirror(id="b", pos=(160.0, 100.0)),
    }
    note = Annotation(id="n", pos=(130.0, 160.0), text="Periscope", targets=["a", "b"])
    note.resolve_links(comps)
    span = note._span
    assert span is not None
    assert span.x0 <= 100.0 and span.x1 >= 160.0
    # bracket rail, two end ticks and a stem
    assert len(note.local_patches(STYLE)) == 4


def test_annotation_with_one_target_draws_a_plain_leader():
    comps = {"a": Mirror(id="a", pos=(0.0, 0.0))}
    note = Annotation(id="n", pos=(0.0, 40.0), text="here", target="a")
    note.resolve_links(comps)
    assert len(note.local_patches(STYLE)) == 1


def test_annotation_without_targets_draws_only_text():
    note = Annotation(id="n", pos=(0, 0), text="free text")
    note.resolve_links({})
    assert note.local_patches(STYLE) == []
    assert note.local_texts(STYLE)[0].text == "free text"


def test_annotation_falls_back_to_the_label_field():
    assert Annotation(id="n", pos=(0, 0), label="Periscope").text == "Periscope"
