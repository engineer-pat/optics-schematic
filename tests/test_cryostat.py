"""The sectioned cryostat and the dimension lines it is built to carry."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from opticsschematic import Beam, Bench, Cryostat, Dimension, Lens, Vec2  # noqa: E402
from opticsschematic.components import CRYOSTAT_DIMENSIONS  # noqa: E402
from opticsschematic.components.dimension import dimension_artists, measure  # noqa: E402
from opticsschematic.schema import BenchValidationError, load_bench  # noqa: E402
from opticsschematic.style import Style  # noqa: E402

STYLE = Style.publication()
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


# -- measure / dimension_artists ----------------------------------------------


def test_measure_aligned_offsets_along_the_left_normal():
    geo = measure(Vec2(0, 0), Vec2(10, 0), offset=5)
    assert geo.value == pytest.approx(10)
    assert tuple(geo.a) == pytest.approx((0, 5))
    assert tuple(geo.b) == pytest.approx((10, 5))
    neg = measure(Vec2(0, 0), Vec2(10, 0), offset=-5)
    assert tuple(neg.a) == pytest.approx((0, -5))


def test_measure_x_and_y_take_one_component():
    gx = measure(Vec2(0, 0), Vec2(30, 8), offset=4, along="x")
    assert gx.value == pytest.approx(30)
    assert gx.a.y == gx.b.y == pytest.approx(12)  # from the higher feature
    gy = measure(Vec2(0, 0), Vec2(30, 8), offset=-4, along="y")
    assert gy.value == pytest.approx(8)
    assert gy.a.x == gy.b.x == pytest.approx(-4)  # from the feature further left


def test_measure_rejects_unknown_mode():
    with pytest.raises(ValueError, match="along"):
        measure(Vec2(0, 0), Vec2(1, 0), along="z")


def test_dimension_text_defaults_to_the_measured_value():
    _, spec, _ = dimension_artists(Vec2(0, 0), Vec2(12.5, 0), STYLE, offset=-3)
    assert spec.text == "12.5 mm"
    assert spec.va == "top"  # below the line, away from the features
    _, spec, _ = dimension_artists(Vec2(0, 0), Vec2(12.5, 0), STYLE, text="WD", fmt="{:.0f}")
    assert spec.text == "WD"
    _, spec, _ = dimension_artists(Vec2(0, 0), Vec2(5, 0), STYLE, value=200, fmt="{:.0f} mm")
    assert spec.text == "200 mm"


def test_short_dimension_points_arrows_in_from_outside():
    artists, _, points = dimension_artists(Vec2(0, 0), Vec2(1, 0), STYLE, extension=False)
    assert len(artists) == 3  # two arrows and the line between them
    assert min(p.x for p in points) < 0 < 1 < max(p.x for p in points)


def test_text_at_end_sits_past_the_end():
    _, spec, _ = dimension_artists(
        Vec2(0, 0), Vec2(0, 20), STYLE, offset=-5, along="y", text_at="end"
    )
    assert spec.xy == pytest.approx((-5, 20))
    assert spec.va == "bottom" and spec.ha == "right"


# -- the dimension component --------------------------------------------------


def test_dimension_component_tracks_ports():
    lens = Lens(id="l", pos=(0, 0))
    dim = Dimension(id="d", start="l", end=[50, 0], along="x", offset=-10)
    bench = Bench(components=[lens, dim])
    bench.resolve_links()
    assert dim.measured() == pytest.approx(50)
    lens.pos = (10.0, 0.0)
    bench.resolve_links()
    assert dim.measured() == pytest.approx(40)
    assert dim.local_patches(STYLE) and dim.local_texts(STYLE)[0].text == "40.0 mm"


def test_dimension_stays_out_of_the_parts_table():
    bench = Bench(
        components=[
            Lens(id="l", pos=(0, 0), part="LA1433"),
            Dimension(id="d", start="l", end=[9, 0]),
        ],
        beams=[Beam(path=["l", (9, 0)])],
    )
    ids = [row["id"] for row in bench.parts_table()]
    assert "d" not in ids


def test_dimension_reference_errors_are_validation_errors(tmp_path):
    path = tmp_path / "b.yml"
    path.write_text(
        "components:\n"
        "  - {id: l, kind: lens, pos: [0, 0]}\n"
        "  - {id: d, kind: dimension, start: 'l:nope', end: [1, 2]}\n"
        "  - {id: e, kind: dimension, start: l}\n"
        "  - {id: f, kind: dimension, start: ghost, end: l}\n",
        encoding="utf-8",
    )
    with pytest.raises(BenchValidationError) as info:
        load_bench(path)
    text = str(info.value)
    assert "no port 'nope'" in text
    assert "needs both 'start' and 'end'" in text
    assert "unknown component id 'ghost'" in text


# -- cryostat geometry --------------------------------------------------------


def test_sample_stack_ports_are_in_order():
    c = Cryostat(id="c", pos=(0, 0), sample_x=-5)
    p = c.local_ports()
    xs = [
        p[k][0]
        for k in (
            "window",
            "window_inner",
            "shield_window",
            "sample",
            "sample_back",
            "carrier_back",
            "mount_back",
            "cold_finger",
        )
    ]
    assert xs == sorted(xs)
    assert p["sample"] == pytest.approx((-5, 0))
    assert p["mount_face"][0] == pytest.approx(p["carrier_back"][0])


def test_named_dimension_values_follow_the_geometry():
    c = Cryostat(
        id="c",
        pos=(0, 0),
        radius=60,
        wall=3,
        window_thickness=3,
        shield_gap=7,
        sample_x=0,
        sample_offset=2.5,
        sample_size=(1, 8),
    )
    v = c.dimension_values()
    assert v["window_to_sample"] == pytest.approx(57)  # outer face 60, window 3
    assert v["window_outer_to_sample"] == pytest.approx(60)
    assert v["shield_to_sample"] == pytest.approx(50)
    assert v["sample_height"] == pytest.approx(8)
    assert v["sample_offset"] == pytest.approx(2.5)
    assert set(v) == set(CRYOSTAT_DIMENSIONS)


def test_no_carrier_drops_its_ports_and_dimension():
    c = Cryostat(id="c", pos=(0, 0), carrier_size=None, dimensions=["carrier_thickness"])
    assert "carrier" not in c.local_ports()
    assert "carrier_thickness" not in c.dimension_values()
    assert c._dimension_specs() == []
    assert c.local_patches(STYLE)


def test_ports_rotate_with_the_cryostat():
    c = Cryostat(id="c", pos=(100, 100), angle=-90, radius=50)
    assert tuple(c.port("window")) == pytest.approx((100, 150))
    assert tuple(c.port("cold_finger")) == pytest.approx((100, 50))


@pytest.mark.parametrize("shape", ["round", "rect"])
def test_both_shapes_draw_with_every_dimension(shape):
    c = Cryostat(
        id="c",
        pos=(0, 0),
        shape=shape,
        shield_window=True,
        sample_label="DUT",
        dimensions=sorted(CRYOSTAT_DIMENSIONS),
    )
    texts = c.local_texts(STYLE)
    assert len(texts) == len(CRYOSTAT_DIMENSIONS) + 1
    assert texts[-1].text == "DUT"
    assert c.local_patches(STYLE)


def test_dimensions_grow_the_extent():
    plain = Cryostat(id="c", pos=(0, 0), radius=20, mount_size=(4, 30))
    dimmed = Cryostat(
        id="c",
        pos=(0, 0),
        radius=20,
        mount_size=(4, 30),
        dimensions=["window_to_sample", "shield_to_sample", "mount_thickness"],
    )
    assert dimmed.extent().y0 < plain.extent().y0


def test_custom_dimension_between_ports():
    c = Cryostat(
        id="c",
        pos=(0, 0),
        dimensions=[
            {
                "from": "mount_face",
                "to": "cold_finger",
                "along": "x",
                "text": "cold finger",
                "offset": -30,
            }
        ],
    )
    (spec,) = c._dimension_specs()
    assert spec["offset"] == -30 and spec["text"] == "cold finger"


@pytest.mark.parametrize(
    "dims, match",
    [
        (["window_to_sampel"], "Did you mean 'window_to_sample'"),
        ([{"from": "sample"}], "both 'from' and 'to'"),
        ([{"name": "sample_height", "colour": "red"}], "unknown key"),
        ([42], "a name or a mapping"),
    ],
)
def test_bad_dimension_specs_are_rejected(dims, match):
    with pytest.raises(ValueError, match=match):
        Cryostat(id="c", pos=(0, 0), dimensions=dims)


def test_unknown_custom_port_is_reported():
    c = Cryostat(id="c", pos=(0, 0), dimensions=[{"from": "sample", "to": "nowhere"}])
    with pytest.raises(ValueError, match="'nowhere' does not exist"):
        c._dimension_specs()


def test_bad_shape_and_cramped_geometry():
    with pytest.raises(ValueError, match="shape"):
        Cryostat(id="c", pos=(0, 0), shape="oval")
    with pytest.raises(ValueError, match="no room"):
        Cryostat(id="c", pos=(0, 0), radius=10, wall=3, shield_gap=8)


def test_cryostat_is_on_the_parts_table_and_not_an_optic():
    assert Cryostat.parts_table_include
    assert getattr(Cryostat, "optical_role", None) is None


# -- the example ---------------------------------------------------------------


def test_cryostat_example_renders(tmp_path):
    bench = Bench.from_yaml(EXAMPLES / "cryostat_mount.yml")
    out = bench.save(tmp_path / "c.png", width_mm="single", dpi=80)
    assert out.exists() and out.stat().st_size > 0
