"""Parts-table export: ordering, de-duplication, sections and formats."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

from opticsschematic import (  # noqa: E402
    Annotation,
    Beam,
    BeamStop,
    Bench,
    Camera,
    Dewar,
    Mirror,
    Stage,
    WedgePlate,
)
from opticsschematic.cli import main  # noqa: E402
from opticsschematic.parts import UNROUTED_HEADING, to_latex, to_markdown  # noqa: E402


@pytest.fixture
def bench() -> Bench:
    return Bench(
        components=[
            Mirror(
                id="m1",
                pos=(0.0, 0.0),
                angle=-45.0,
                label="Fold mirror",
                part="Thorlabs PF10-03-P01",
                vendor="Thorlabs",
                note="Steers into the wedge",
            ),
            WedgePlate(
                id="wedge",
                pos=(0.0, 80.0),
                angle=-60.0,
                label="Wedge beamsplitter",
                part="Thorlabs BSF2550",
                vendor="Thorlabs",
            ),
            Camera(
                id="cam",
                pos=(80.0, 80.0),
                label="Beam profiler",
                part="DataRay WinCamD-LCM",
                vendor="DataRay",
            ),
            BeamStop(id="dump", pos=(0.0, 140.0), angle=-90.0, label="Beam stop"),
            Stage(
                id="stage_x",
                pos=(0.0, -40.0),
                axis="X",
                label="Translation stage",
                part="Newport IMS300LM-S",
                vendor="Newport",
                carries=["m1"],
            ),
            Dewar(id="dewar", pos=(200.0, 80.0), radius=40.0, label="Dewar"),
            Annotation(id="note", pos=(0.0, 200.0), text="Periscope", targets=["m1"]),
        ],
        beams=[
            Beam(id="main", path=["m1", "wedge", "dump"]),
            Beam(id="pickoff", path=["wedge:r1", "cam"], color="beam_weak"),
        ],
    )


# -- ordering and de-duplication ---------------------------------------------


def test_rows_follow_the_beam_path(bench):
    rows = bench.parts_table()
    routed = [r["id"] for r in rows if r["section"] == "beam"]
    assert routed == ["m1", "wedge", "dump", "cam"]


def test_rows_are_numbered_from_one(bench):
    rows = bench.parts_table()
    assert [r["index"] for r in rows] == list(range(1, len(rows) + 1))


def test_a_component_on_two_beams_is_listed_once_with_a_note(bench):
    rows = {r["id"]: r for r in bench.parts_table()}
    assert sum(1 for r in bench.parts_table() if r["id"] == "wedge") == 1
    assert rows["wedge"]["beams"] == ["main", "pickoff"]
    assert "also on pickoff" in rows["wedge"]["role"].lower()


def test_the_note_field_becomes_the_role(bench):
    rows = {r["id"]: r for r in bench.parts_table()}
    assert rows["m1"]["role"] == "Steers into the wedge"


def test_naming_a_beam_walks_it_first(bench):
    rows = bench.parts_table(beam="pickoff")
    routed = [r["id"] for r in rows if r["section"] == "beam"]
    assert routed[:2] == ["wedge", "cam"]
    assert set(routed) == {"m1", "wedge", "dump", "cam"}


def test_unknown_beam_name_is_reported(bench):
    with pytest.raises(KeyError, match="ghost"):
        bench.parts_table(beam="ghost")


def test_order_by_id_and_kind(bench):
    by_id = [r["id"] for r in bench.parts_table(order_by="id") if r["section"] == "beam"]
    assert by_id == sorted(by_id)
    by_kind = [r["kind"] for r in bench.parts_table(order_by="kind") if r["section"] == "beam"]
    assert by_kind == sorted(by_kind)


def test_unknown_order_by_is_reported(bench):
    with pytest.raises(ValueError, match="unknown order_by"):
        bench.parts_table(order_by="sideways")


# -- the unrouted section ----------------------------------------------------


def test_components_off_the_beam_path_come_last_grouped_by_kind(bench):
    rows = bench.parts_table()
    loose = [r for r in rows if r["section"] == "unrouted"]
    assert [r["id"] for r in loose] == ["dewar", "stage_x"]
    assert [r["kind"] for r in loose] == sorted(r["kind"] for r in loose)
    # and they really are after the routed rows
    assert rows.index(loose[0]) > max(i for i, r in enumerate(rows) if r["section"] == "beam")


def test_annotations_are_not_hardware(bench):
    assert "note" not in [r["id"] for r in bench.parts_table()]


def test_unrouted_section_can_be_suppressed(bench):
    rows = bench.parts_table(include_unrouted=False)
    assert all(r["section"] == "beam" for r in rows)


def test_element_falls_back_to_the_box_title_then_the_id():
    from opticsschematic import Box

    bench = Bench(
        components=[
            Box(id="opg", pos=(0, 0), title="Optical Parametric Generator", part="PG400"),
            Mirror(id="bare", pos=(100, 0)),
        ],
        beams=[Beam(id="b", path=["opg", "bare"])],
    )
    rows = {r["id"]: r for r in bench.parts_table()}
    assert rows["opg"]["element"] == "Optical Parametric Generator"
    assert rows["bare"]["element"] == "bare"


# -- formats -----------------------------------------------------------------


def test_markdown_is_a_pipe_table_with_the_canonical_columns(bench):
    text = bench.parts_table(format="markdown")
    lines = text.splitlines()
    assert lines[0].startswith("| #")
    for heading in ("Element", "Part", "Vendor", "Role"):
        assert heading in lines[0]
    assert set(lines[1]) <= set("|-")
    assert "Thorlabs PF10-03-P01" in text
    assert UNROUTED_HEADING in text


def test_markdown_columns_are_padded_to_a_constant_width(bench):
    lines = bench.parts_table(format="markdown").splitlines()
    assert len({len(line) for line in lines}) == 1


def test_latex_uses_booktabs_rules(bench):
    text = bench.parts_table(format="latex")
    assert r"\begin{tabular}" in text
    assert r"\toprule" in text and r"\midrule" in text and r"\bottomrule" in text
    assert text.rstrip().endswith(r"\end{tabular}")
    assert r"\multicolumn{5}{l}" in text  # the unrouted section heading


def test_latex_escapes_special_characters():
    bench = Bench(
        components=[Mirror(id="m", pos=(0, 0), label="50% mirror & mount", part="AR_coated #2")],
        beams=[Beam(id="b", path=["m", (50, 0)])],
    )
    text = bench.parts_table(format="latex")
    assert r"50\% mirror \& mount" in text
    assert r"AR\_coated \#2" in text


def test_latex_can_be_wrapped_in_a_float(bench):
    rows = bench.parts_table()
    text = to_latex(rows, caption="Optical components", label="tbl:parts")
    assert r"\begin{table}" in text
    assert r"\caption{Optical components}" in text
    assert r"\label{tbl:parts}" in text


def test_rows_format_returns_dicts(bench):
    rows = bench.parts_table(format="rows")
    assert isinstance(rows, list) and isinstance(rows[0], dict)
    assert {"index", "element", "part", "vendor", "role"} <= set(rows[0])


def test_unknown_format_is_reported(bench):
    with pytest.raises(ValueError, match="unknown table format"):
        bench.parts_table(format="html")


def test_dataframe_format(bench):
    pd = pytest.importorskip("pandas")
    frame = bench.parts_table(format="dataframe")
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == ["#", "Element", "Part", "Vendor", "Role"]
    assert len(frame) == len(bench.parts_table())


def test_empty_bench_still_renders_headings():
    empty = Bench(components=[], beams=[])
    assert "Element" in to_markdown(empty.parts_table())


# -- the figure and the table cannot drift -----------------------------------


def test_table_tracks_a_change_to_the_bench(bench):
    before = {r["id"]: r["part"] for r in bench.parts_table()}
    bench.component("m1").part = "Thorlabs PF10-03-G01"
    after = {r["id"]: r["part"] for r in bench.parts_table()}
    assert before["m1"] != after["m1"] == "Thorlabs PF10-03-G01"


def test_a_component_removed_from_every_beam_moves_to_the_unrouted_section(bench):
    bench.beam("main").path = ["m1", "wedge"]
    rows = {r["id"]: r for r in bench.parts_table()}
    assert rows["dump"]["section"] == "unrouted"


# -- CLI ---------------------------------------------------------------------


def test_cli_table_prints_markdown(tmp_path, capsys):
    assert main(["table", "examples/minimal.yml"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("| #")
    assert "Thorlabs LA1433-C" in out


def test_cli_table_formats(capsys):
    assert main(["table", "examples/minimal.yml", "-f", "latex"]) == 0
    assert r"\toprule" in capsys.readouterr().out
    assert main(["table", "examples/minimal.yml", "-f", "csv"]) == 0
    assert capsys.readouterr().out.startswith("#,Element,Part,Vendor,Role")


def test_cli_table_writes_a_file(tmp_path, capsys):
    out = tmp_path / "parts.md"
    assert main(["table", "examples/minimal.yml", "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8").startswith("| #")
    assert "wrote" in capsys.readouterr().out


def test_cli_table_reports_a_bad_bench(tmp_path, capsys):
    src = tmp_path / "bad.yml"
    src.write_text("components:\n  - id: m\n    kind: nope\n    pos: [0, 0]\n", encoding="utf-8")
    assert main(["table", str(src)]) == 1
    assert "unknown kind" in capsys.readouterr().err
