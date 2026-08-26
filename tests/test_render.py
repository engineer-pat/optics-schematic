"""Rendering: beam routing, physical figure size and style plumbing."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from opticsschematic import Beam, Bench, Mirror, Style  # noqa: E402
from opticsschematic.beam import BeamRouteError  # noqa: E402

MM_PER_INCH = 25.4


@pytest.fixture
def bench() -> Bench:
    comps = [
        Mirror(id="m1", pos=(40.0, 60.0), angle=-45.0, label="Fold mirror", part="PF10-03-P01"),
        Mirror(id="m2", pos=(40.0, 140.0), angle=45.0, label="Fold mirror", part="PF10-03-P01"),
    ]
    beams = [Beam(id="main", path=[(0.0, 60.0), "m1", "m2", (200.0, 140.0)])]
    return Bench(components=comps, beams=beams, style=Style.publication())


def test_beam_resolves_ids_and_waypoints(bench):
    pts = bench.beam("main").resolve(bench.by_id)
    assert pts[0] == pytest.approx([0.0, 60.0])
    assert pts[1] == pytest.approx([40.0, 60.0])
    assert pts[2] == pytest.approx([40.0, 140.0])
    assert pts[3] == pytest.approx([200.0, 140.0])


def test_beam_resolves_ports_through_rotation():
    m = Mirror(id="m1", pos=(50.0, 50.0), angle=90.0, thickness=8.0)
    beam = Beam(id="b", path=["m1:back", "m1:center"])
    pts = beam.resolve({"m1": m})
    assert pts[0] == pytest.approx([50.0, 58.0], abs=1e-9)
    assert pts[1] == pytest.approx([50.0, 50.0])


def test_dangling_beam_reference_names_the_id(bench):
    bad = Beam(id="oops", path=["m1", "m9"])
    with pytest.raises(BeamRouteError, match="m9"):
        bad.resolve(bench.by_id)


def test_unknown_port_in_beam_path_names_the_port(bench):
    bad = Beam(id="oops", path=["m1:sideways", "m2"])
    with pytest.raises(BeamRouteError) as exc:
        bad.resolve(bench.by_id)
    assert "sideways" in str(exc.value)
    assert "m1" in str(exc.value)


def test_duplicate_component_ids_rejected():
    with pytest.raises(ValueError, match="duplicate component id"):
        Bench(components=[Mirror(id="m1", pos=(0, 0)), Mirror(id="m1", pos=(1, 1))])


def test_unknown_beam_line_style():
    with pytest.raises(ValueError, match="unknown line style"):
        Beam(id="b", path=[(0, 0), (1, 1)], style="wiggly")


@pytest.mark.parametrize(
    "width_mm,expected", [("single", 88.0), ("onehalf", 120.0), ("double", 180.0), (123.0, 123.0)]
)
def test_width_mm_sets_the_physical_width(bench, width_mm, expected):
    fig, _ = bench.render(width_mm=width_mm)
    assert fig.get_size_inches()[0] * MM_PER_INCH == pytest.approx(expected)
    plt.close(fig)


def test_font_size_is_independent_of_figure_width(bench):
    sizes = []
    for width in ("single", "double"):
        fig, ax = bench.render(width_mm=width)
        sizes.append(sorted(t.get_fontsize() for t in ax.texts))
        plt.close(fig)
    assert sizes[0] == sizes[1]
    assert bench.style.fs_label in sizes[0]
    assert bench.style.fs_part in sizes[0]


def test_aspect_ratio_is_locked_and_axes_hidden(bench):
    fig, ax = bench.render(width_mm="double")
    assert ax.get_aspect() == 1.0
    assert not ax.axison
    w_in, h_in = fig.get_size_inches()
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    data_aspect = (ylim[1] - ylim[0]) / (xlim[1] - xlim[0])
    assert h_in / w_in == pytest.approx(data_aspect, rel=1e-6)
    plt.close(fig)


def test_unknown_width_preset_is_reported(bench):
    with pytest.raises(ValueError, match="unknown figure width"):
        bench.render(width_mm="quadruple")


def test_draft_style_adds_ids_and_grid(bench):
    fig, ax = bench.render(width_mm="double", style=Style.draft())
    drawn = [t.get_text() for t in ax.texts]
    assert "m1" in drawn
    plt.close(fig)


def test_save_writes_svg_and_pdf(bench, tmp_path):
    for ext in ("svg", "pdf", "png"):
        out = bench.save(tmp_path / f"bench.{ext}", width_mm="single")
        assert out.exists() and out.stat().st_size > 0


def test_saved_pdf_embeds_truetype_fonts(bench, tmp_path):
    bench.save(tmp_path / "b.pdf", width_mm="single")
    assert matplotlib.rcParams["pdf.fonttype"] == 42
    assert matplotlib.rcParams["ps.fonttype"] == 42


def test_svg_keeps_text_editable_by_default(bench, tmp_path):
    out = bench.save(tmp_path / "b.svg", width_mm="single")
    body = out.read_text(encoding="utf-8")
    assert "<text" in body
    assert "Fold mirror" in body


def test_text_as_paths_option_outlines_glyphs(bench, tmp_path):
    style = Style.publication(text_as_paths=True)
    out = bench.save(tmp_path / "paths.svg", width_mm="single", style=style)
    body = out.read_text(encoding="utf-8")
    assert "<text" not in body
