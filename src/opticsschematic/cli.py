"""Command-line entry point.

    opticsschematic render bench.yml -o fig/bench.pdf --width double
    opticsschematic check bench.yml
    opticsschematic kinds

Exit status is 0 on success, 1 on a bench that does not validate or does not
render, and 2 on a usage error.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .bench import Bench
from .components.base import COMPONENT_REGISTRY, component_kinds
from .parts import COLUMNS, parts_rows, render_table
from .schema import BenchValidationError, load_bench
from .style import FIGURE_WIDTHS_MM, Style

__all__ = ["main", "build_parser"]

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def _width(value: str) -> float | str:
    if value.lower() in FIGURE_WIDTHS_MM:
        return value.lower()
    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a width in mm or one of {', '.join(FIGURE_WIDTHS_MM)}, got {value!r}"
        ) from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opticsschematic",
        description="Draw optical bench schematics from a YAML bench description.",
    )
    parser.add_argument("--version", action="version", version=f"opticsschematic {__version__}")
    subs = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    render = subs.add_parser("render", help="render a bench to SVG, PDF or PNG")
    render.add_argument("bench", type=Path, help="bench description (YAML)")
    render.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output file; defaults to the bench name with the chosen format",
    )
    render.add_argument(
        "-f",
        "--format",
        default=None,
        choices=("svg", "pdf", "png", "eps"),
        help="output format when -o is not given (default: pdf)",
    )
    render.add_argument(
        "-w",
        "--width",
        type=_width,
        default="double",
        metavar="MM",
        help="physical figure width: a number of mm, or single/onehalf/double (default: double)",
    )
    render.add_argument(
        "-s",
        "--style",
        choices=Style.PRESETS,
        default=None,
        help="override the style preset named in the file",
    )
    render.add_argument("--dpi", type=float, default=None, help="raster resolution (default: 300)")
    render.add_argument(
        "--text-as-paths",
        action="store_true",
        help="outline text instead of embedding it (SVG appearance is then guaranteed)",
    )
    render.add_argument("--transparent", action="store_true", help="write a transparent background")
    render.add_argument("-q", "--quiet", action="store_true", help="only report failures")

    check = subs.add_parser(
        "check", help="validate a bench and report label collisions without writing a figure"
    )
    check.add_argument("bench", type=Path, help="bench description (YAML)")
    check.add_argument(
        "-w",
        "--width",
        type=_width,
        default="double",
        metavar="MM",
        help="width to check label placement at (placement depends on it)",
    )
    check.add_argument(
        "--strict",
        action="store_true",
        help="treat label collisions and placement warnings as failures",
    )
    check.add_argument(
        "--reflect-tol",
        type=float,
        default=1.0,
        metavar="DEG",
        help="how far a drawn beam turn may stray from the law of reflection (default: 1)",
    )
    check.add_argument(
        "--no-reflections",
        action="store_true",
        help="skip the mirror-angle check",
    )

    table = subs.add_parser("table", help="print the parts table for a bench")
    table.add_argument("bench", type=Path, help="bench description (YAML)")
    table.add_argument(
        "-f",
        "--format",
        default="markdown",
        choices=("markdown", "latex", "rows", "csv"),
        help="output format (default: markdown)",
    )
    table.add_argument("-b", "--beam", default=None, metavar="ID", help="walk this beam first")
    table.add_argument(
        "--order-by",
        default="beam",
        choices=("beam", "id", "kind"),
        help="row order (default: beam path order)",
    )
    table.add_argument(
        "--no-unrouted",
        action="store_true",
        help="leave out components that no beam passes through",
    )
    table.add_argument(
        "-o", "--output", type=Path, default=None, help="write to a file instead of stdout"
    )

    kinds = subs.add_parser("kinds", help="list the component kinds this version knows")
    kinds.add_argument("--verbose", "-v", action="store_true", help="show ports and defaults")

    return parser


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def _load(path: Path) -> Bench:
    if not path.exists():
        raise SystemExit(f"opticsschematic: no such bench file: {path}")
    return load_bench(path)


def _resolve_style(bench: Bench, name: str | None, args: argparse.Namespace) -> Style:
    style = Style.preset(name) if name else bench.style
    if getattr(args, "text_as_paths", False):
        style = style.replace(text_as_paths=True)
    return style


def cmd_render(args: argparse.Namespace) -> int:
    bench = _load(args.bench)
    style = _resolve_style(bench, args.style, args)

    out = args.output
    if out is None:
        out = args.bench.with_suffix(f".{args.format or 'pdf'}")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bench.save(
            out,
            width_mm=args.width,
            style=style,
            dpi=args.dpi,
            transparent=args.transparent,
        )
    for warning in caught:
        print(f"warning: {warning.message}", file=sys.stderr)

    if not args.quiet:
        w, h = bench.figure_size_mm(args.width)
        print(f"wrote {out}  ({w:.1f} x {h:.1f} mm, {len(bench.components)} components)")
    return EXIT_OK


def cmd_check(args: argparse.Namespace) -> int:
    bench = _load(args.bench)
    print(
        f"{args.bench}: valid -- {len(bench.components)} components, {len(bench.beams)} beams, "
        f"style {bench.style.name!r}"
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        collisions = bench.check_overlaps(width_mm=args.width)

    for warning in caught:
        print(f"  placement: {warning.message}", file=sys.stderr)
    for row in collisions:
        print(
            f"  overlap ({row['kind']}): {row['a']} / {row['b']}, {row['area_mm2']:.1f} mm^2",
            file=sys.stderr,
        )

    reflections = [] if args.no_reflections else bench.check_reflections(args.reflect_tol)
    for row in reflections:
        print(f"  optics: {row['message']}", file=sys.stderr)

    problems = len(caught) + len(collisions)
    if problems:
        print(
            f"  {problems} placement problem(s); set label_pos on the components named above",
            file=sys.stderr,
        )
    else:
        print("  no label collisions")
    if reflections:
        # a beam turn no optic could produce is a wrong figure, not a cosmetic
        # one, so it fails the check even without --strict
        print(
            f"  {len(reflections)} beam turn(s) the optics cannot produce; "
            "fix the angles named above",
            file=sys.stderr,
        )
        return EXIT_FAILED
    elif not args.no_reflections:
        print("  every beam turn matches its optic")
    if problems and args.strict:
        return EXIT_FAILED
    return EXIT_OK


def cmd_kinds(args: argparse.Namespace) -> int:
    for name in component_kinds():
        cls = COMPONENT_REGISTRY[name]
        if not args.verbose:
            summary = (cls.__doc__ or "").strip().splitlines()[0] if cls.__doc__ else ""
            print(f"{name:<15} {summary}")
            continue
        print(name)
        try:
            ports = ", ".join(sorted(cls(id="_").local_ports()))
        except Exception:  # pragma: no cover - components needing more arguments
            ports = "(needs arguments)"
        print(f"  class  {cls.__name__}")
        print(f"  ports  {ports}")
        print(f"  keys   {', '.join(sorted(cls.field_names() | set(cls.EXTRA_KEYS)))}")
    return EXIT_OK


def cmd_table(args: argparse.Namespace) -> int:
    bench = _load(args.bench)
    rows = parts_rows(
        bench,
        beam=args.beam,
        order_by=args.order_by,
        include_unrouted=not args.no_unrouted,
    )
    if args.format == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow([heading for _, heading in COLUMNS])
        writer.writerows([[row[key] for key, _ in COLUMNS] for row in rows])
        text = buffer.getvalue().rstrip("\n")
    elif args.format == "rows":
        text = "\n".join(repr(row) for row in rows)
    else:
        text = render_table(rows, format=args.format)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.output}  ({len(rows)} rows)")
    else:
        print(text)
    return EXIT_OK


COMMANDS = {
    "render": cmd_render,
    "check": cmd_check,
    "table": cmd_table,
    "kinds": cmd_kinds,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return COMMANDS[args.command](args)
    except BenchValidationError as exc:
        print(exc, file=sys.stderr)
        return EXIT_FAILED
    except SystemExit as exc:
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr)
            return EXIT_USAGE
        return int(exc.code or EXIT_OK)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
