"""YAML loading, strict validation and the CLI."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

from opticsschematic import Bench, Style  # noqa: E402
from opticsschematic.cli import main  # noqa: E402
from opticsschematic.schema import BenchValidationError, build_bench, load_yaml  # noqa: E402

GOOD = """
meta:
  title: "Test bench"
  style: publication
  grid: 25.0

components:
  - id: src
    kind: box
    pos: [40, 120]
    size: [70, 32]
    title: "Laser"

  - id: m1
    kind: mirror
    pos: [200, 120]
    angle: 45
    flip: true    # the dashed branch carries on straight when it is flipped out
    label: "Fold mirror"
    part: "Thorlabs PF10-03-P01"
    label_pos: W

  - id: cam
    kind: camera
    pos: [200, 50]
    angle: -90
    label: "Camera"

beams:
  - id: main
    path: [src, m1, cam]
  - id: branch
    path: ["m1:reflect", [260, 120], cam]
    style: dashed
    color: beam_weak
"""


def write(tmp_path: Path, text: str, name: str = "bench.yml") -> Path:
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def load(tmp_path: Path, text: str) -> Bench:
    return Bench.from_yaml(write(tmp_path, text))


def line_containing(path: Path, needle: str) -> int:
    """1-based line number of the first line containing ``needle``."""
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return i
    raise AssertionError(f"{needle!r} not found in {path}")


def errors_from(tmp_path: Path, text: str) -> list[str]:
    with pytest.raises(BenchValidationError) as exc:
        Bench.from_yaml(write(tmp_path, text))
    return [str(issue) for issue in exc.value.issues]


# -- happy path --------------------------------------------------------------


def test_loads_a_valid_bench(tmp_path):
    bench = load(tmp_path, GOOD)
    assert [c.id for c in bench.components] == ["src", "m1", "cam"]
    assert [b.id for b in bench.beams] == ["main", "branch"]
    assert bench.meta["title"] == "Test bench"
    assert bench.source is not None


def test_meta_grid_number_sets_pitch_and_turns_the_grid_on(tmp_path):
    bench = load(tmp_path, GOOD)
    assert bench.style.grid is True
    assert bench.style.grid_pitch == 25.0


def test_meta_grid_boolean_is_accepted(tmp_path):
    bench = load(tmp_path, GOOD.replace("grid: 25.0", "grid: false"))
    assert bench.style.grid is False


def test_style_tokens_can_be_overridden_from_yaml(tmp_path):
    bench = load(
        tmp_path,
        """
        meta:
          style:
            preset: slide
            fs_label: 11
            colors:
              beam: "#0057b7"
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
        """,
    )
    assert bench.style.name == "slide"
    assert bench.style.fs_label == 11
    assert bench.style.color("beam") == "#0057b7"


def test_beam_options_survive_the_round_trip(tmp_path):
    bench = load(tmp_path, GOOD)
    branch = bench.beam("branch")
    assert branch.style == "dashed"
    assert branch.color == "beam_weak"
    assert branch.path[1] == (260.0, 120.0)


def test_a_bench_with_no_beams_is_fine(tmp_path):
    bench = load(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
        """,
    )
    assert bench.beams == []


def test_renders_after_loading(tmp_path):
    bench = load(tmp_path, GOOD)
    out = bench.save(tmp_path / "out.svg", width_mm="single")
    assert out.exists()


# -- validation --------------------------------------------------------------


def test_unknown_kind_reports_line_and_id(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
          - id: m2
            kind: mirrror
            pos: [50, 0]
        """,
    )
    assert len(issues) == 1
    # component errors point at the start of the entry, not the offending key
    expected = line_containing(tmp_path / "bench.yml", "id: m2")
    assert f":{expected}:" in issues[0]
    assert "'m2'" in issues[0]
    assert "mirrror" in issues[0]
    assert "Did you mean 'mirror'" in issues[0]


def test_dangling_beam_reference_reports_line_and_id(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
        beams:
          - id: main
            path: [m1, ghost]
        """,
    )
    assert len(issues) == 1
    expected = line_containing(tmp_path / "bench.yml", "id: main")
    assert f":{expected}:" in issues[0]
    assert "ghost" in issues[0]
    assert "path[1]" in issues[0]


def test_unknown_port_reports_line_and_the_available_ports(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
          - id: m2
            kind: mirror
            pos: [50, 0]
        beams:
          - id: main
            path: [m1, "m2:relfect"]
        """,
    )
    assert len(issues) == 1
    assert "relfect" in issues[0]
    assert "reflect" in issues[0]
    assert "'m2'" in issues[0]


def test_duplicate_id_reports_both_lines(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
          - id: m1
            kind: mirror
            pos: [50, 0]
        """,
    )
    assert len(issues) == 1
    lines = (tmp_path / "bench.yml").read_text(encoding="utf-8").splitlines()
    first, second = [i for i, ln in enumerate(lines, start=1) if "id: m1" in ln]
    assert f":{second}:" in issues[0]
    assert f"first defined at line {first}" in issues[0]


def test_missing_required_fields_are_reported(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - kind: mirror
            pos: [0, 0]
          - id: m2
            pos: [50, 0]
          - id: m3
            kind: mirror
        """,
    )
    joined = "\n".join(issues)
    assert "missing required field 'id'" in joined
    assert "missing required field 'kind'" in joined
    assert "missing required field 'pos'" in joined


def test_unknown_component_key_is_rejected_not_ignored(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
            colour: red
        """,
    )
    assert len(issues) == 1
    assert "colour" in issues[0]
    assert "'m1'" in issues[0]


def test_every_problem_is_reported_not_just_the_first(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: nonsense
            pos: [0, 0]
          - id: m2
            kind: alsononsense
            pos: [50, 0]
          - id: m3
            kind: mirror
        """,
    )
    assert len(issues) == 3


def test_cross_references_are_validated(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
          - id: s1
            kind: stage
            pos: [0, -30]
            carries: [m1, ghost]
        """,
    )
    assert len(issues) == 1
    assert "ghost" in issues[0]
    assert f":{line_containing(tmp_path / 'bench.yml', 'id: s1')}:" in issues[0]


def test_bad_label_pos_is_rejected(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
            label: "Mirror"
            label_pos: NNW
        """,
    )
    assert "NNW" in issues[0]


def test_bad_pos_is_rejected(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: 40
        """,
    )
    assert "'pos' must be [x, y]" in issues[0]


def test_unknown_top_level_key_is_rejected(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        componets:
          - id: m1
            kind: mirror
            pos: [0, 0]
        """,
    )
    assert "componets" in issues[0]
    assert "Did you mean 'components'" in issues[0]


def test_unknown_meta_key_is_rejected(tmp_path):
    issues = errors_from(tmp_path, "meta:\n  titel: hello\ncomponents: []\n")
    assert "titel" in issues[0]


def test_beam_needs_two_points(tmp_path):
    issues = errors_from(
        tmp_path,
        """
        components:
          - id: m1
            kind: mirror
            pos: [0, 0]
        beams:
          - id: main
            path: [m1]
        """,
    )
    assert "at least two points" in issues[0]


def test_yaml_syntax_error_reports_a_line(tmp_path):
    with pytest.raises(BenchValidationError) as exc:
        Bench.from_yaml(write(tmp_path, "components:\n  - id: m1\n   kind: mirror\n"))
    assert "YAML syntax error" in str(exc.value)
    assert exc.value.issues[0].line is not None


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(BenchValidationError, match="cannot read bench file"):
        Bench.from_yaml(tmp_path / "nope.yml")


def test_empty_document_is_an_error(tmp_path):
    with pytest.raises(BenchValidationError, match="empty"):
        Bench.from_yaml(write(tmp_path, "\n"))


def test_build_bench_accepts_a_plain_dict():
    bench = build_bench(
        {"components": [{"id": "m1", "kind": "mirror", "pos": [0, 0]}]}, source="inline"
    )
    assert bench.component("m1").kind == "mirror"


def test_line_numbers_survive_a_plain_parse(tmp_path):
    path = write(tmp_path, GOOD)
    data = load_yaml(path)
    assert data["components"][0].line == line_containing(path, "id: src")
    assert data["beams"][0].line == line_containing(path, "id: main")


# -- examples ----------------------------------------------------------------


EXAMPLES = sorted(Path(__file__).resolve().parents[1].joinpath("examples").glob("*.yml"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_every_example_validates_and_renders(path, tmp_path):
    bench = Bench.from_yaml(path)
    for ext in ("svg", "pdf"):
        out = bench.save(tmp_path / f"{path.stem}.{ext}", width_mm="double")
        assert out.exists() and out.stat().st_size > 0


# -- CLI ---------------------------------------------------------------------


def test_cli_render_writes_the_requested_file(tmp_path, capsys):
    src = write(tmp_path, GOOD)
    out = tmp_path / "fig.svg"
    assert main(["render", str(src), "-o", str(out), "-w", "single"]) == 0
    assert out.exists()
    assert "wrote" in capsys.readouterr().out


def test_cli_render_defaults_to_pdf_beside_the_bench(tmp_path):
    src = write(tmp_path, GOOD)
    assert main(["render", str(src), "-q"]) == 0
    assert src.with_suffix(".pdf").exists()


def test_cli_render_honours_the_style_override(tmp_path):
    src = write(tmp_path, GOOD)
    out = tmp_path / "fig.svg"
    assert main(["render", str(src), "-o", str(out), "-s", "slide"]) == 0
    assert out.exists()


def test_cli_check_passes_a_clean_bench(tmp_path, capsys):
    assert main(["check", str(write(tmp_path, GOOD))]) == 0
    assert "valid" in capsys.readouterr().out


def test_cli_reports_validation_failures_and_exits_nonzero(tmp_path, capsys):
    src = write(tmp_path, "components:\n  - id: m1\n    kind: nope\n    pos: [0, 0]\n")
    assert main(["check", str(src)]) == 1
    assert "unknown kind" in capsys.readouterr().err


def test_cli_missing_file_exits_usage(tmp_path, capsys):
    assert main(["render", str(tmp_path / "absent.yml")]) == 2
    assert "no such bench file" in capsys.readouterr().err


def test_cli_kinds_lists_every_registered_kind(capsys):
    assert main(["kinds"]) == 0
    out = capsys.readouterr().out
    for kind in ("mirror", "lens", "wedge_plate", "beam_expander", "dewar"):
        assert kind in out


def test_cli_bad_width_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["render", str(write(tmp_path, GOOD)), "-w", "enormous"])
    assert exc.value.code == 2


def test_cli_style_preset_names_match_the_style_class():
    assert set(Style.PRESETS) == {"publication", "slide", "draft"}
