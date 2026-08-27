"""Component placement: ports, extents and rotated patch geometry."""

from __future__ import annotations

import math

import pytest

from opticsschematic import (
    BeamStop,
    Camera,
    EnergyMeter,
    Lens,
    Mirror,
    NDFilter,
    Polarizer,
    Shutter,
)
from opticsschematic.components import component_kinds, get_component_class
from opticsschematic.components.base import UnknownPortError
from opticsschematic.components.optics import LENS_KINDS
from opticsschematic.style import Style


def test_mirror_is_registered():
    assert "mirror" in component_kinds()
    assert get_component_class("mirror") is Mirror
    assert Mirror.kind == "mirror"


def test_unknown_kind_names_the_offender():
    with pytest.raises(KeyError, match="unknown component kind 'mirrorr'"):
        get_component_class("mirrorr")


def test_ports_are_placed_in_table_coordinates():
    m = Mirror(id="m1", pos=(100.0, 50.0), thickness=6.0)
    assert tuple(m.port("center")) == pytest.approx((100.0, 50.0))
    assert tuple(m.port("back")) == pytest.approx((106.0, 50.0))
    assert tuple(m.port()) == pytest.approx((100.0, 50.0))


def test_ports_follow_rotation():
    m = Mirror(id="m1", pos=(0.0, 0.0), angle=90.0, thickness=6.0)
    # the substrate now sits above the face
    assert tuple(m.port("back")) == pytest.approx((0.0, 6.0), abs=1e-12)


def test_unknown_port_lists_the_alternatives():
    m = Mirror(id="m1", pos=(0.0, 0.0))
    with pytest.raises(UnknownPortError) as exc:
        m.port("relfect")
    assert "m1" in str(exc.value)
    assert "reflect" in str(exc.value)


def test_mirror_face_normal_at_45_degrees():
    """A mirror at 45 deg has its face along the '\\' diagonal.

    The face is the local x=0 plane, so its direction is local +y rotated by
    the mount angle, and its normal is local -x rotated the same way.
    """
    m = Mirror(id="m1", pos=(10.0, 10.0), angle=45.0, size=20.0)
    top = m.port("top")
    bottom = m.port("bottom")
    face_dir = (top - bottom).unit()
    assert tuple(face_dir) == pytest.approx((-math.sqrt(0.5), math.sqrt(0.5)))

    normal = (m.port("face") - m.port("back")).unit()
    assert tuple(normal) == pytest.approx((-math.sqrt(0.5), -math.sqrt(0.5)))


def test_extent_grows_when_rotated():
    m = Mirror(id="m1", pos=(0.0, 0.0), size=25.4, thickness=5.0)
    flat = m.extent()
    assert flat.height == pytest.approx(25.4)

    turned = Mirror(id="m2", pos=(0.0, 0.0), size=25.4, thickness=5.0, angle=45.0).extent()
    assert turned.width > flat.width
    assert turned.height < flat.height


def test_flip_mount_extends_the_bbox_downwards():
    plain = Mirror(id="a", pos=(0, 0)).local_bbox()
    flipper = Mirror(id="b", pos=(0, 0), flip=True).local_bbox()
    assert flipper.y0 < plain.y0
    assert len(Mirror(id="b", pos=(0, 0), flip=True).local_patches(Style.publication())) > len(
        Mirror(id="a", pos=(0, 0)).local_patches(Style.publication())
    )


def test_label_block_lines():
    style = Style.publication()
    m = Mirror(id="m1", pos=(0, 0), label="Fold mirror", part="PF10-03-P01")
    lines = m.label_lines(style)
    assert [line[0] for line in lines] == ["Fold mirror", "PF10-03-P01"]
    assert lines[0][1] == "label"
    assert lines[1][1] == "part"


def test_from_spec_keeps_unknown_keys_in_extra():
    m = Mirror.from_spec({"id": "m1", "pos": [1, 2], "size": 12.7, "controller": "KSC101"})
    assert m.size == 12.7
    assert m.extra["controller"] == "KSC101"
    assert m.label_lines(Style.publication())[-1][0] == "KSC101"


# -- stage 2: the simple component library ----------------------------------


def test_every_simple_kind_is_registered():
    expected = {
        "mirror",
        "lens",
        "polarizer",
        "waveplate",
        "iris",
        "nd_filter",
        "window",
        "beamsplitter",
        "shutter",
        "beam_stop",
        "camera",
        "energy_meter",
        "sample",
    }
    assert expected <= set(component_kinds())


@pytest.mark.parametrize("variant", sorted(LENS_KINDS))
def test_every_lens_variant_draws_a_closed_convex_free_outline(variant):
    lens = Lens(id="l", pos=(0, 0), variant=variant, diameter=25.4)
    outline = lens.outline()
    assert len(outline) >= 4
    box = lens.local_bbox()
    assert box.height == pytest.approx(25.4)
    # the body never pinches shut, even for the two concave variants
    xs_at_centre = [x for x, y in outline if abs(y) < 1e-9]
    assert max(xs_at_centre) - min(xs_at_centre) > 0.5
    assert len(lens.local_patches(Style.publication())) >= 1


def test_achromat_adds_a_cement_line():
    style = Style.publication()
    plain = Lens(id="a", pos=(0, 0), variant="biconvex").local_patches(style)
    doublet = Lens(id="b", pos=(0, 0), variant="achromat").local_patches(style)
    assert len(doublet) == len(plain) + 1


def test_concave_lens_thickens_rather_than_pinching():
    lens = Lens(id="l", pos=(0, 0), variant="biconcave", diameter=50.0, thickness=1.0)
    assert lens.body_thickness > 1.0
    assert lens.body_thickness > 2.0 * abs(lens.sags[0])


def test_unknown_lens_variant_names_the_component_and_options():
    with pytest.raises(ValueError) as exc:
        Lens(id="l7", pos=(0, 0), variant="parabolic")
    assert "l7" in str(exc.value)
    assert "biconvex" in str(exc.value)


def test_lens_variant_alias_from_yaml_extra():
    lens = Lens.from_spec({"id": "l", "pos": [0, 0], "lens_kind": "achromat"})
    assert lens.variant == "achromat"
    assert "lens_kind" not in lens.extra


def test_nd_filter_stacks_and_rejects_silly_counts():
    nd = NDFilter(id="nd", pos=(0, 0), count=3)
    assert len(nd.local_patches(Style.publication())) == 3
    assert nd.local_bbox().width > NDFilter(id="n1", pos=(0, 0), count=1).local_bbox().width
    with pytest.raises(ValueError, match="count must be 1, 2 or 3"):
        NDFilter(id="nd", pos=(0, 0), count=4)


def test_wire_grid_polarizer_draws_wires():
    style = Style.publication()
    grid = Polarizer(id="p", pos=(0, 0), variant="wire_grid").local_patches(style)
    sheet = Polarizer(id="p", pos=(0, 0), variant="sheet").local_patches(style)
    assert len(grid) > len(sheet)


def test_rotatable_indicator_grows_the_box_upwards_only():
    plain = Polarizer(id="p", pos=(0, 0)).local_bbox()
    turny = Polarizer(id="p", pos=(0, 0), rotatable=True).local_bbox()
    assert turny.y1 > plain.y1
    assert turny.y0 == pytest.approx(plain.y0)


def test_beam_stop_exposes_a_dump_port():
    stop = BeamStop(id="bs", pos=(10.0, 5.0))
    assert tuple(stop.port("dump")) == pytest.approx((10.0, 5.0))


def test_camera_travel_arrow_extends_the_box():
    plain = Camera(id="c", pos=(0, 0)).local_bbox()
    scanning = Camera(id="c", pos=(0, 0), travel="z").local_bbox()
    assert scanning.y0 < plain.y0
    assert Camera(id="c", pos=(0, 0), travel="z").local_texts(Style.publication())


def test_detector_faces_sit_at_the_component_origin():
    for comp in (
        BeamStop(id="a", pos=(30.0, 40.0)),
        Camera(id="b", pos=(30.0, 40.0)),
        EnergyMeter(id="c", pos=(30.0, 40.0)),
    ):
        assert tuple(comp.port("in")) == pytest.approx((30.0, 40.0))


def test_shutter_controller_becomes_a_third_label_line():
    sh = Shutter(id="sh", pos=(0, 0), label="Shutter", part="SH05R", controller="KSC101")
    assert [line[0] for line in sh.label_lines(Style.publication())] == [
        "Shutter",
        "SH05R",
        "KSC101",
    ]


def test_show_part_drops_the_catalogue_line_only():
    style = Style.publication()
    full = Mirror(id="m", pos=(0, 0), label="Fold mirror", part="PF10-03-P01")
    terse = Mirror(id="m", pos=(0, 0), label="Fold mirror", part="PF10-03-P01", show_part=False)
    assert [line[0] for line in full.label_lines(style)] == ["Fold mirror", "PF10-03-P01"]
    assert [line[0] for line in terse.label_lines(style)] == ["Fold mirror"]
    # the part is still there for the parts table
    assert terse.part == "PF10-03-P01"
