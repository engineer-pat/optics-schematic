"""Geometry helpers: transforms, boxes and polyline routing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from opticsschematic.geometry import (
    BBox,
    Vec2,
    compass_offset,
    global_to_local,
    local_to_global,
    polyline,
    polyline_length,
    taper_polygon,
    vertex_normals,
)


def test_vec2_algebra():
    a = Vec2(3.0, 4.0)
    assert a.norm == pytest.approx(5.0)
    assert tuple(a.unit()) == pytest.approx((0.6, 0.8))
    assert tuple(a + (1, 1)) == (4.0, 5.0)
    assert tuple(a - (1, 1)) == (2.0, 3.0)
    assert tuple(a * 2) == (6.0, 8.0)
    assert a.dot((1, 0)) == pytest.approx(3.0)
    assert tuple(a.perp()) == (-4.0, 3.0)


def test_vec2_rotation_is_ccw():
    assert tuple(Vec2(1.0, 0.0).rotated(90.0)) == pytest.approx((0.0, 1.0), abs=1e-12)
    assert Vec2(0.0, 1.0).angle_deg == pytest.approx(90.0)


def test_local_to_global_matches_rotate_then_translate():
    got = local_to_global([(1.0, 0.0), (0.0, 1.0)], (10.0, 20.0), 90.0)
    assert got[0] == pytest.approx([10.0, 21.0], abs=1e-12)
    assert got[1] == pytest.approx([9.0, 20.0], abs=1e-12)


def test_global_to_local_round_trip():
    pts = [(1.0, 2.0), (-3.0, 5.0)]
    fwd = local_to_global(pts, (17.0, -4.0), 37.0)
    back = global_to_local(fwd, (17.0, -4.0), 37.0)
    assert back == pytest.approx(np.asarray(pts))


def test_bbox_union_expand_and_overlap():
    a = BBox(0, 0, 10, 10)
    b = BBox(5, 5, 20, 20)
    assert a.union(b).as_tuple() == (0, 0, 20, 20)
    assert a.overlap_area(b) == pytest.approx(25.0)
    assert a.expanded(1).as_tuple() == (-1, -1, 11, 11)
    assert a.intersects(b)
    assert not a.intersects(BBox(11, 11, 12, 12))
    assert a.distance_to((13, 10)) == pytest.approx(3.0)
    assert a.distance_to((5, 5)) == 0.0


def test_bbox_normalises_inverted_input():
    assert BBox(10, 10, 0, 0).as_tuple() == (0, 0, 10, 10)


def test_compass_offset_and_error():
    assert tuple(compass_offset("N", 5)) == pytest.approx((0.0, 5.0))
    assert tuple(compass_offset("e", 5)) == pytest.approx((5.0, 0.0))
    with pytest.raises(ValueError, match="unknown compass point"):
        compass_offset("NNW", 5)


def test_polyline_drops_repeated_points():
    pts = polyline([(0, 0), (0, 0), (10, 0)])
    assert len(pts) == 2
    assert polyline_length(pts) == pytest.approx(10.0)


def test_vertex_normals_bisect_a_corner():
    nrm = vertex_normals(np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]))
    assert nrm[0] == pytest.approx([0.0, 1.0])
    assert nrm[-1] == pytest.approx([-1.0, 0.0])
    assert nrm[1] == pytest.approx([-math.sqrt(0.5), math.sqrt(0.5)])


def test_taper_polygon_widths_ramp_along_the_path():
    ring = taper_polygon(polyline([(0, 0), (100, 0)]), 2.0, 10.0)
    # first and last vertices of the left edge sit at half the stated width
    assert ring[0] == pytest.approx([0.0, 1.0])
    assert ring[1] == pytest.approx([100.0, 5.0])
    assert len(ring) == 4


def test_taper_polygon_needs_two_points():
    with pytest.raises(ValueError, match="at least two points"):
        taper_polygon(np.array([[0.0, 0.0]]), 1.0, 2.0)
