"""The law-of-reflection check behind ``opticsschematic check``."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from opticsschematic import (  # noqa: E402
    Beam,
    Bench,
    Box,
    Lens,
    Mirror,
    Polarizer,
    Vec2,
    WedgePlate,
)
from opticsschematic.cli import main  # noqa: E402
from opticsschematic.components import Beamsplitter, Camera  # noqa: E402
from opticsschematic.reflections import (  # noqa: E402
    angle_between_deg,
    check_reflections,
    reflect,
)

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _fold(angle: float, *, flip: bool = False, to=(100.0, 100.0)) -> Bench:
    """Source at the left, a mirror at (100, 0), a target at ``to``."""
    return Bench(
        components=[
            Box(id="src", pos=(0.0, 0.0), size=(20.0, 10.0)),
            Mirror(id="m", pos=(100.0, 0.0), angle=angle, flip=flip),
            Camera(id="cam", pos=to),
        ],
        beams=[Beam(id="main", path=["src", "m", "cam"])],
    )


# -- vector helpers -----------------------------------------------------------


def test_reflect_is_specular():
    out = reflect(Vec2(1.0, 0.0), Vec2(-1.0, 1.0).unit())
    assert tuple(out) == pytest.approx((0.0, 1.0))


def test_reflect_ignores_normal_sign():
    a = reflect(Vec2(1.0, -0.3), Vec2(0.2, 1.0))
    b = reflect(Vec2(1.0, -0.3), Vec2(-0.2, -1.0))
    assert tuple(a) == pytest.approx(tuple(b))


def test_angle_between():
    assert angle_between_deg(Vec2(1, 0), Vec2(0, 1)) == pytest.approx(90.0)
    assert angle_between_deg(Vec2(1, 0), Vec2(-1, 0)) == pytest.approx(180.0)


# -- mirrors ------------------------------------------------------------------


def test_correct_fold_passes():
    # +x in, turned to +y: needs a "/" mirror with its coating facing up-left
    assert check_reflections(_fold(-45)) == []


def test_correct_fold_down_passes():
    assert check_reflections(_fold(45, to=(100.0, -100.0))) == []


def test_wrong_angle_is_reported_with_the_fix():
    probs = check_reflections(_fold(-15))
    assert len(probs) == 1
    p = probs[0]
    assert (p.beam, p.component, p.problem) == ("main", "m", "reflection")
    # a mirror 30 deg off turns the beam 60 deg off
    assert p.error_deg == pytest.approx(60.0, abs=0.01)
    assert "angle -45 would produce" in p.message


def test_back_side_is_reported():
    # the same surface as -45, with the coating on the far side
    probs = check_reflections(_fold(135))
    assert [p.problem for p in probs] == ["back_side"]
    assert "use angle -45" in probs[0].message


def test_tolerance():
    assert check_reflections(_fold(-45.4)) == []
    assert check_reflections(_fold(-45.4), tol_deg=0.5) != []


def test_straight_through_a_mirror_is_reported():
    probs = check_reflections(_fold(-45, to=(200.0, 0.0)))
    assert [p.problem for p in probs] == ["pass_through"]


def test_straight_through_a_flip_mirror_is_fine():
    assert check_reflections(_fold(-45, flip=True, to=(200.0, 0.0))) == []


def test_off_face_ports_are_not_checked():
    bench = _fold(-120)
    bench.beams[0].path = ["src", "m:back", "cam"]
    assert check_reflections(bench) == []


# -- splitters, transmissive optics --------------------------------------------


def test_beamsplitter_reflects_from_either_face():
    for angle in (45, 225):
        bench = Bench(
            components=[
                Box(id="src", pos=(0.0, 0.0)),
                Beamsplitter(id="bs", pos=(100.0, 0.0), angle=angle),
                Camera(id="t", pos=(200.0, 0.0)),
                Camera(id="r", pos=(100.0, -80.0)),
            ],
            beams=[
                Beam(id="main", path=["src", "bs", "t"]),
                Beam(id="refl", path=["bs:reflect", "r"]),
            ],
        )
        assert check_reflections(bench) == []


def test_branch_start_uses_the_arriving_beam():
    bench = Bench(
        components=[
            Box(id="src", pos=(0.0, 0.0)),
            Beamsplitter(id="bs", pos=(100.0, 0.0), angle=45),
            Camera(id="t", pos=(200.0, 0.0)),
            Camera(id="r", pos=(100.0, 80.0)),  # wrong side for a "\" splitter
        ],
        beams=[
            Beam(id="main", path=["src", "bs", "t"]),
            Beam(id="refl", path=["bs:reflect", "r"]),
        ],
    )
    probs = check_reflections(bench)
    assert len(probs) == 1
    assert probs[0].beam == "refl"
    assert "arriving on beam 'main'" in probs[0].message


def test_beam_bending_at_a_lens_is_reported():
    bench = Bench(
        components=[
            Box(id="src", pos=(0.0, 0.0)),
            Lens(id="l", pos=(100.0, 0.0)),
            Camera(id="cam", pos=(200.0, 40.0)),
        ],
        beams=[Beam(id="main", path=["src", "l", "cam"])],
    )
    probs = check_reflections(bench)
    assert [p.problem for p in probs] == ["transmissive_turn"]


def test_turns_at_unchecked_components_are_free():
    bench = Bench(
        components=[
            Box(id="a", pos=(0.0, 0.0)),
            Box(id="b", pos=(100.0, 0.0)),
            Camera(id="cam", pos=(100.0, 90.0)),
        ],
        beams=[Beam(id="main", path=["a", "b", "cam"])],
    )
    assert check_reflections(bench) == []


def test_polarizer_reject_arm_is_not_checked():
    bench = Bench(
        components=[
            Box(id="src", pos=(0.0, 0.0)),
            Polarizer(id="p", pos=(100.0, 0.0), angle=0),
            Camera(id="t", pos=(200.0, 0.0)),
            Camera(id="stop", pos=(100.0, 50.0)),
        ],
        beams=[
            Beam(id="main", path=["src", "p", "t"]),
            Beam(id="reject", path=["p", "stop"]),
        ],
    )
    assert check_reflections(bench) == []


def test_wedge_front_reflection_is_checked_back_is_not():
    def bench(angle):
        return Bench(
            components=[
                Box(id="src", pos=(0.0, 0.0)),
                WedgePlate(id="w", pos=(100.0, 0.0), angle=angle),
                Camera(id="t", pos=(200.0, 0.0)),
                Camera(id="e", pos=(160.0, -60.0)),
                Camera(id="p", pos=(110.0, -90.0)),
            ],
            beams=[
                Beam(id="main", path=["src", "w:in", "t"]),
                Beam(id="r1", path=["w:r1", "e"]),
                Beam(id="r2", path=["w:r2", "p"]),
            ],
        )

    assert check_reflections(bench(67.5)) == []
    probs = check_reflections(bench(-67.5))
    assert [(p.beam, p.problem) for p in probs] == [("r1", "reflection")]


# -- the reference bench and the CLI ------------------------------------------


@pytest.mark.parametrize("name", ["minimal.yml", "tpa_bench.yml", "cryostat_mount.yml"])
def test_examples_are_optically_consistent(name):
    assert Bench.from_yaml(EXAMPLES / name).check_reflections() == []


def test_cli_check_fails_on_an_impossible_turn(tmp_path, capsys):
    path = tmp_path / "bad.yml"
    path.write_text(
        "components:\n"
        "  - {id: src, kind: box, pos: [0, 0]}\n"
        "  - {id: m, kind: mirror, pos: [100, 0], angle: 135}\n"
        "  - {id: cam, kind: camera, pos: [100, 100]}\n"
        "beams:\n"
        "  - {id: main, path: [src, m, cam]}\n",
        encoding="utf-8",
    )
    assert main(["check", str(path)]) == 1
    err = capsys.readouterr().err
    assert "uncoated back" in err and "'m'" in err
    assert main(["check", str(path), "--no-reflections"]) == 0


def test_cli_check_passes_a_consistent_bench(capsys):
    assert main(["check", str(EXAMPLES / "minimal.yml")]) == 0
    assert "every beam turn matches its optic" in capsys.readouterr().out
