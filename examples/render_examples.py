"""Render every example bench, plus the component gallery, into ``docs/``.

    python examples/render_examples.py

Run this after changing a component's drawing so the README figures stay in
step with the code.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from opticsschematic import Beam, Bench, Style  # noqa: E402
from opticsschematic.components import (  # noqa: E402
    Annotation,
    BeamExpander,
    Beamsplitter,
    BeamStop,
    Box,
    Camera,
    Cryostat,
    Dewar,
    EnergyMeter,
    Iris,
    Lens,
    Mirror,
    NDFilter,
    Polarizer,
    Sample,
    Shutter,
    Stage,
    Waveplate,
    WedgePlate,
    Window,
)
from opticsschematic.components.optics import LENS_KINDS  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DOCS = ROOT / "docs"

#: gallery layout
COLS = 5
DX = 62.0
DY = 66.0


def gallery_bench() -> Bench:
    """One of every component kind, on a grid, each with a beam through it."""
    entries: list[tuple[object, str]] = [
        *[(Lens(id=f"lens_{k}", variant=k, diameter=26), k) for k in sorted(LENS_KINDS)],
        (Mirror(id="mirror"), "mirror"),
        (Mirror(id="mirror_flip", flip=True), "mirror (flip mount)"),
        (Beamsplitter(id="beamsplitter", angle=-45, ratio="50:50"), "beamsplitter"),
        (WedgePlate(id="wedge_plate", angle=-30), "wedge_plate"),
        (Polarizer(id="polarizer", rotatable=True), "polarizer (wire grid)"),
        (Polarizer(id="polarizer_sheet", variant="sheet"), "polarizer (sheet)"),
        (Waveplate(id="waveplate", retardance="lambda/2"), "waveplate"),
        (Iris(id="iris"), "iris"),
        (NDFilter(id="nd_filter", count=3, od="OD 2.0"), "nd_filter"),
        (Window(id="window"), "window"),
        (Shutter(id="shutter"), "shutter"),
        (
            BeamExpander(
                id="beam_expander",
                magnification=5,
                length=48,
                input_diameter=10,
                output_diameter=26,
            ),
            "beam_expander",
        ),
        (BeamStop(id="beam_stop"), "beam_stop"),
        (Camera(id="camera", travel="z"), "camera"),
        (EnergyMeter(id="energy_meter"), "energy_meter"),
        (Sample(id="sample"), "sample"),
        (Stage(id="stage", size=(44, 16), axis="X"), "stage"),
        (Dewar(id="dewar", radius=22, window=(180, 60)), "dewar"),
        (
            Cryostat(
                id="cryostat",
                radius=26,
                wall=2.0,
                window_aperture=14,
                window_thickness=2.0,
                shield_gap=3.5,
                shield_aperture=9,
                cold_finger_width=7,
                mount_size=(4, 16),
                carrier_size=(1.2, 10),
                sample_size=(0.8, 5),
                sample_x=-4,
            ),
            "cryostat",
        ),
        (Box(id="box", size=(46, 24), title="Instrument"), "box"),
    ]

    components: list[object] = []
    beams: list[Beam] = []
    x = y = 0.0
    for index, (comp, caption) in enumerate(entries):
        comp.pos = (x, y)
        comp.label = caption
        comp.label_pos = "S"
        components.append(comp)
        if isinstance(comp, Cryostat):
            beams.append(Beam(id="b_cryostat", path=[(x - 34, y), "cryostat:sample"], width=0.9))
        elif not isinstance(comp, (Stage, Dewar, Box)):
            beams.append(Beam(id=f"b_{comp.id}", path=[(x - 25, y), (x + 25, y)], width=0.9))
        x += DX
        if (index + 1) % COLS == 0:
            x, y = 0.0, y - DY

    box_pos = next(c.pos for c in components if c.id == "box")
    components.append(
        Annotation(
            id="annotation",
            pos=(box_pos[0] + 4.0, box_pos[1] - 34.0),
            text="annotation",
            target="box",
            bracket=False,
        )
    )
    return Bench(
        components=components,
        beams=beams,
        style=Style.publication(margin_mm=10, label_offset_mm=13),
        meta={"title": "Component gallery"},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DOCS, help="output directory")
    parser.add_argument("--dpi", type=float, default=200.0)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    for path in sorted(HERE.glob("*.yml")):
        bench = Bench.from_yaml(path)
        for suffix in ("png", "svg", "pdf"):
            out = args.out / f"{path.stem}.{suffix}"
            bench.save(out, width_mm="double", dpi=args.dpi)
            print(f"wrote {out.relative_to(ROOT)}")

    gallery = gallery_bench()
    for suffix in ("png", "svg"):
        out = args.out / f"gallery.{suffix}"
        gallery.save(out, width_mm=250, dpi=args.dpi)
        print(f"wrote {out.relative_to(ROOT)}")

    table = args.out / "tpa_bench_parts.md"
    table.write_text(
        Bench.from_yaml(HERE / "tpa_bench.yml").parts_table(format="markdown") + "\n",
        encoding="utf-8",
    )
    print(f"wrote {table.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
