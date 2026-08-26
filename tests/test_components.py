"""Component placement: ports, extents and rotated patch geometry."""

from __future__ import annotations

import math

import pytest

from opticsschematic import Mirror
from opticsschematic.components import component_kinds, get_component_class
from opticsschematic.components.base import UnknownPortError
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
