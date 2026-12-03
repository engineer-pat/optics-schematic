"""The :class:`Bench` container: holds components and beams, and renders them.

Sizing policy, which is the whole point of the module: the figure is created at
its **true physical width** and the height follows from the data aspect ratio,
so a font size of 8 pt is 8 pt in the finished document.  Nothing is scaled
after the fact.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .beam import Beam
from .components._draw import Z_GRID, Z_TEXT, Z_WARN
from .components.base import Component, TextSpec
from .geometry import BBox, Vec2
from .style import Style, resolve_width_mm

__all__ = ["Bench", "MM_PER_PT", "PT_PER_MM"]

MM_PER_INCH = 25.4
MM_PER_PT = 25.4 / 72.0
PT_PER_MM = 72.0 / 25.4

#: how close two successive auto-fit views must be (mm) before we stop iterating
_FIT_TOL = 0.25
_MAX_FIT_PASSES = 4


def _apply_output_rcparams() -> None:
    """Embed fonts as TrueType (many journals reject Type 3) and keep SVG text live."""
    mpl.rcParams["pdf.fonttype"] = 42
    mpl.rcParams["ps.fonttype"] = 42


@dataclass
class Bench:
    """A bench description: components, beams and the style used to draw them."""

    components: list[Component] = field(default_factory=list)
    beams: list[Beam] = field(default_factory=list)
    style: Style = field(default_factory=Style.publication)
    meta: dict[str, Any] = field(default_factory=dict)
    source: str | None = None

    def __post_init__(self) -> None:
        self._check_duplicate_ids()
        self._label_boxes: dict[str, BBox] = {}
        self._warned: set[str] = set()

    # -- loading -----------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> Bench:
        """Load and validate a bench description from a YAML file."""
        from .schema import load_bench

        return load_bench(path)

    @classmethod
    def from_dict(cls, data: dict[str, Any], source: str | None = None) -> Bench:
        """Validate an already-parsed bench description and build a bench."""
        from .schema import build_bench

        return build_bench(data, source=source)

    # -- container ---------------------------------------------------------
    def _check_duplicate_ids(self) -> None:
        seen: dict[str, int] = {}
        for comp in self.components:
            seen[comp.id] = seen.get(comp.id, 0) + 1
        dupes = sorted(k for k, n in seen.items() if n > 1)
        if dupes:
            raise ValueError(f"duplicate component id(s): {', '.join(dupes)}")

    @property
    def by_id(self) -> dict[str, Component]:
        return {c.id: c for c in self.components}

    def component(self, cid: str) -> Component:
        try:
            return self.by_id[cid]
        except KeyError:
            raise KeyError(
                f"no component with id {cid!r}; known ids: {', '.join(sorted(self.by_id))}"
            ) from None

    def beam(self, bid: str) -> Beam:
        for b in self.beams:
            if b.id == bid:
                return b
        known = ", ".join(sorted(str(b.id) for b in self.beams if b.id))
        raise KeyError(f"no beam with id {bid!r}; known beams: {known or '<none>'}")

    def add(self, *items: Component | Beam) -> Bench:
        for item in items:
            if isinstance(item, Beam):
                self.beams.append(item)
            else:
                self.components.append(item)
        self._check_duplicate_ids()
        return self

    # -- geometry ----------------------------------------------------------
    def resolve_links(self) -> None:
        """Let components that name other components look them up.

        Runs before every measurement and every draw, so cable runs and stage
        payload outlines track the components they reference.
        """
        comps = self.by_id
        for comp in self.components:
            comp.resolve_links(comps)

    def geometry_bbox(self) -> BBox:
        """Bounding box of components and beam paths, ignoring labels."""
        self.resolve_links()
        boxes = [c.extent() for c in self.components]
        comps = self.by_id
        for beam in self.beams:
            pts = beam.resolve(comps)
            pad = max(beam.taper) / 2.0 if beam.taper else 0.0
            boxes.append(BBox.from_points(pts).expanded(pad))
        box = BBox.union_all(boxes)
        if box is None:
            return BBox(0.0, 0.0, 100.0, 100.0)
        if box.width < 1e-6 or box.height < 1e-6:
            box = box.expanded(max(box.width, box.height, 10.0))
        return box

    # -- rendering ---------------------------------------------------------
    def render(
        self,
        width_mm: float | str = "double",
        style: Style | None = None,
        dpi: float | None = None,
    ) -> tuple[Figure, Axes]:
        """Draw the bench and return ``(figure, axes)``.

        ``width_mm`` is the final physical width: a number of millimetres or
        one of ``"single"`` (88), ``"onehalf"`` (120), ``"double"`` (180).
        """
        style = style or self.style
        _apply_output_rcparams()
        width = resolve_width_mm(width_mm)

        self._warned = set()
        view = self.geometry_bbox().expanded(style.margin_mm)
        fig: Figure | None = None
        with mpl.rc_context(self._rc_overrides(style)):
            for _ in range(_MAX_FIT_PASSES):
                if fig is not None:
                    plt.close(fig)
                fig, ax = self._new_figure(view, width, style, dpi)
                self._draw(ax, style, width)
                needed = self._measure_content(fig, ax).expanded(style.margin_mm)
                if self._view_is_stable(view, needed):
                    break
                view = self._grow(view, needed)
        assert fig is not None
        return fig, fig.axes[0]

    def _rc_overrides(self, style: Style) -> dict[str, Any]:
        rc: dict[str, Any] = {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "path" if style.text_as_paths else "none",
            "font.size": style.fs_label,
            "axes.linewidth": style.lw_thin,
            "figure.facecolor": style.color("background", "white"),
            "savefig.facecolor": style.color("background", "white"),
        }
        if style.font_family:
            rc["font.family"] = style.font_family
        return rc

    @staticmethod
    def _view_is_stable(view: BBox, needed: BBox) -> bool:
        return all(
            abs(a - b) <= _FIT_TOL
            for a, b in zip(view.as_tuple(), view.union(needed).as_tuple(), strict=False)
        )

    @staticmethod
    def _grow(view: BBox, needed: BBox) -> BBox:
        return view.union(needed)

    def _new_figure(
        self, view: BBox, width_mm: float, style: Style, dpi: float | None
    ) -> tuple[Figure, Axes]:
        scale = width_mm / view.width  # figure mm per table mm
        height_mm = view.height * scale
        fig = plt.figure(
            figsize=(width_mm / MM_PER_INCH, height_mm / MM_PER_INCH),
            dpi=dpi or style.dpi,
            facecolor=style.color("background", "white"),
        )
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(view.x0, view.x1)
        ax.set_ylim(view.y0, view.y1)
        ax.set_axis_off()
        ax.set_facecolor(style.color("background", "white"))
        # data millimetres per typographic point, for text-metric conversions
        ax._os_data_per_pt = MM_PER_PT / scale  # type: ignore[attr-defined]
        ax._os_view = view  # type: ignore[attr-defined]
        return fig, ax

    # -- drawing passes ----------------------------------------------------
    def _draw(self, ax: Axes, style: Style, width_mm: float) -> None:
        view: BBox = ax._os_view  # type: ignore[attr-defined]
        self._text_artists: list[Text] = []
        self._label_boxes = {}

        if style.grid:
            self._draw_grid(ax, style, view)
        self._draw_beams(ax, style)
        self._draw_components(ax, style)
        self._draw_labels(ax, style)
        self._draw_draft_aids(ax, style, view, width_mm)

    def _draw_grid(self, ax: Axes, style: Style, view: BBox) -> None:
        pitch = float(style.grid_pitch)
        if pitch <= 0:
            return
        xs = np.arange(math.ceil(view.x0 / pitch) * pitch, view.x1 + pitch * 0.5, pitch)
        ys = np.arange(math.ceil(view.y0 / pitch) * pitch, view.y1 + pitch * 0.5, pitch)
        if len(xs) == 0 or len(ys) == 0:
            return
        gx, gy = np.meshgrid(xs, ys)
        ax.plot(
            gx.ravel(),
            gy.ravel(),
            linestyle="none",
            marker="+",
            markersize=style.grid_marker_size * 4.0,
            markeredgewidth=style.lw_hairline,
            color=style.color("grid"),
            zorder=Z_GRID,
        )

    def _draw_beams(self, ax: Axes, style: Style) -> None:
        comps = self.by_id
        for beam in self.beams:
            for artist in beam.artists(comps, style):
                self._add(ax, artist)
            for spec in beam.texts(comps, style):
                self._place_text(ax, style, spec.xy, spec)

    def _draw_components(self, ax: Axes, style: Style) -> None:
        self.resolve_links()
        for comp in self.components:
            transform = comp.transform(ax)
            extra = comp.draft_patches(style) if style.show_carried else []
            for artist in [*comp.local_patches(style), *extra]:
                artist.set_transform(transform)
                self._add(ax, artist)
            for spec in comp.local_texts(style):
                xy = comp.to_global(spec.xy)
                self._place_text(ax, style, xy, spec, rotation=comp.angle if spec.rotate else 0.0)

    @staticmethod
    def _add(ax: Axes, artist: Artist) -> None:
        if isinstance(artist, Line2D):
            ax.add_line(artist)
        else:
            ax.add_patch(artist)

    # -- text --------------------------------------------------------------
    def _place_text(
        self,
        ax: Axes,
        style: Style,
        xy: Vec2 | tuple[float, float],
        spec: TextSpec,
        rotation: float = 0.0,
    ) -> Text:
        p = Vec2.of(xy)
        text = ax.annotate(
            spec.text,
            xy=(p.x, p.y),
            xytext=spec.offset_pt,
            textcoords="offset points",
            fontsize=spec.resolved_size(style),
            color=style.color(spec.color),
            ha=spec.ha,
            va=spec.va,
            rotation=rotation,
            rotation_mode="anchor",
            fontweight=spec.weight,
            fontstyle="italic" if spec.italic else "normal",
            zorder=spec.zorder,
            annotation_clip=False,
        )
        self._text_artists.append(text)
        return text

    def _draw_label_block(
        self,
        ax: Axes,
        style: Style,
        anchor: Vec2,
        lines: Sequence[tuple[str, str, str]],
        ha: str,
        va: str,
    ) -> list[Text]:
        """Stack a label block at ``anchor``, offsetting lines in points.

        Offsetting in points rather than data units keeps the block's internal
        spacing identical at every figure width.
        """
        sizes = [
            {"label": style.fs_label, "part": style.fs_part}.get(tok, style.fs_label)
            for _, tok, _ in lines
        ]
        heights = [s * style.label_line_spacing for s in sizes]
        total = sum(heights)
        top = {"bottom": total, "center": total / 2.0, "top": 0.0}.get(va, total / 2.0)

        out: list[Text] = []
        y = top
        for (txt, size_tok, color_tok), h in zip(lines, heights, strict=False):
            text = ax.annotate(
                txt,
                xy=(anchor.x, anchor.y),
                xytext=(0.0, y),
                textcoords="offset points",
                ha=ha,
                va="top",
                fontsize={"label": style.fs_label, "part": style.fs_part}.get(
                    size_tok, style.fs_label
                ),
                color=style.color(color_tok),
                zorder=Z_TEXT,
                annotation_clip=False,
            )
            self._text_artists.append(text)
            out.append(text)
            y -= h
        return out

    def _draw_labels(self, ax: Axes, style: Style) -> None:
        """Minimal label placement (compass points and explicit offsets).

        Auto-placement and leader lines arrive with the label system.
        """
        from .labels import place_labels

        place_labels(self, ax, style)

    # -- draft aids --------------------------------------------------------
    def _draw_draft_aids(self, ax: Axes, style: Style, view: BBox, width_mm: float) -> None:
        if style.show_extents:
            for comp in self.components:
                box = comp.extent()
                ax.add_patch(
                    plt.Rectangle(
                        (box.x0, box.y0),
                        box.width,
                        box.height,
                        facecolor="none",
                        edgecolor=style.color("grid"),
                        linewidth=style.lw_hairline,
                        linestyle=(0, (1, 1)),
                        zorder=Z_GRID + 0.1,
                    )
                )
        if style.show_ids:
            for comp in self.components:
                box = comp.extent()
                self._text_artists.append(
                    ax.annotate(
                        comp.id,
                        xy=(box.x1, box.y1),
                        xytext=(1.5, 1.5),
                        textcoords="offset points",
                        fontsize=style.fs_id,
                        color=style.color("accent"),
                        ha="left",
                        va="bottom",
                        zorder=Z_WARN,
                        annotation_clip=False,
                    )
                )
        if style.show_coords:
            title = self.meta.get("title")
            corner = (
                f"{title + '  |  ' if title else ''}"
                f"x {view.x0:.0f}..{view.x1:.0f} mm, y {view.y0:.0f}..{view.y1:.0f} mm, "
                f"figure {width_mm:.0f} mm wide"
            )
            self._text_artists.append(
                ax.annotate(
                    corner,
                    xy=(view.x0, view.y0),
                    xytext=(4.0, 4.0),
                    textcoords="offset points",
                    fontsize=style.fs_id,
                    color=style.color("text_muted"),
                    ha="left",
                    va="bottom",
                    zorder=Z_WARN,
                    annotation_clip=False,
                )
            )

    # -- measurement -------------------------------------------------------
    @staticmethod
    def _renderer(fig: Figure):
        try:
            return fig.canvas.get_renderer()  # type: ignore[attr-defined]
        except AttributeError:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            FigureCanvasAgg(fig)
            return fig.canvas.get_renderer()  # type: ignore[attr-defined]

    def text_bbox(self, fig: Figure, ax: Axes, text: Text) -> BBox | None:
        try:
            window = text.get_window_extent(renderer=self._renderer(fig))
        except (RuntimeError, ValueError):  # pragma: no cover - backend dependent
            return None
        pts = ax.transData.inverted().transform([[window.x0, window.y0], [window.x1, window.y1]])
        return BBox(float(pts[0][0]), float(pts[0][1]), float(pts[1][0]), float(pts[1][1]))

    def _measure_content(self, fig: Figure, ax: Axes) -> BBox:
        boxes = [self.geometry_bbox()]
        for text in getattr(self, "_text_artists", []):
            box = self.text_bbox(fig, ax, text)
            if box is not None:
                boxes.append(box)
        return BBox.union_all(boxes) or self.geometry_bbox()

    # -- overlap checking --------------------------------------------------
    def check_overlaps(
        self, width_mm: float | str = "double", style: Style | None = None
    ) -> list[dict[str, Any]]:
        """Label blocks that collide with each other or with component bodies.

        Returns one record per collision with the ids involved and the
        overlapping area in square millimetres.
        """
        style = style or self.style
        fig, _ = self.render(width_mm=width_mm, style=style)
        boxes = dict(self._label_boxes)
        plt.close(fig)

        out: list[dict[str, Any]] = []
        ids = sorted(boxes)
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                area = boxes[a].overlap_area(boxes[b])
                if area > 0:
                    out.append({"kind": "label/label", "a": a, "b": b, "area_mm2": area})
        for cid, box in boxes.items():
            for comp in self.components:
                if comp.id == cid:
                    continue
                area = box.overlap_area(comp.extent())
                if area > 0:
                    out.append(
                        {"kind": "label/component", "a": cid, "b": comp.id, "area_mm2": area}
                    )
        out.sort(key=lambda r: -r["area_mm2"])
        return out

    # -- optics checking -----------------------------------------------------
    def check_reflections(self, tol_deg: float = 1.0) -> list[dict[str, Any]]:
        """Beam turns the optic at that vertex could not physically produce.

        Applies the law of reflection at every mirror and splitter a beam turns
        at, and flags beams that bend at a lens, iris, shutter or expander.  One
        record per problem; see :mod:`opticsschematic.reflections`.
        """
        from .reflections import check_reflections

        return [p.as_dict() for p in check_reflections(self, tol_deg=tol_deg)]

    # -- parts table --------------------------------------------------------
    def parts_table(
        self,
        format: str = "rows",
        beam: str | None = None,
        order_by: str = "beam",
        include_unrouted: bool = True,
    ):
        """The bill of materials, in beam-path order.

        Generated from the same object the figure is drawn from, so the two
        cannot disagree.  ``format`` is ``rows`` (a list of dicts),
        ``markdown``, ``latex`` (booktabs) or ``dataframe`` (needs the
        ``table`` extra).
        """
        from .parts import parts_rows, render_table

        rows = parts_rows(self, beam=beam, order_by=order_by, include_unrouted=include_unrouted)
        return render_table(rows, format=format)

    # -- output ------------------------------------------------------------
    def save(
        self,
        path: str | Path,
        width_mm: float | str = "double",
        style: Style | None = None,
        dpi: float | None = None,
        transparent: bool = False,
        close: bool = True,
        **savefig_kwargs: Any,
    ) -> Path:
        """Render and write to ``path``; the extension picks the format."""
        style = style or self.style
        out = Path(path)
        if out.parent and not out.parent.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
        with mpl.rc_context(self._rc_overrides(style)):
            fig, _ = self.render(width_mm=width_mm, style=style, dpi=dpi)
            fig.savefig(
                out,
                dpi=dpi or style.dpi,
                transparent=transparent,
                facecolor="none" if transparent else style.color("background", "white"),
                **savefig_kwargs,
            )
            if close:
                plt.close(fig)
        return out

    def figure_size_mm(self, width_mm: float | str = "double") -> tuple[float, float]:
        """The physical figure size this bench renders to, without drawing it."""
        fig, _ = self.render(width_mm=width_mm)
        size = fig.get_size_inches() * MM_PER_INCH
        plt.close(fig)
        return (float(size[0]), float(size[1]))

    # -- misc --------------------------------------------------------------
    def warn(self, message: str) -> None:
        warnings.warn(message, UserWarning, stacklevel=2)

    def warn_once(self, key: str, message: str) -> None:
        """Warn about ``key`` at most once per render.

        The auto-fit loop draws the figure several times; a placement warning
        should still reach the user exactly once.
        """
        if key in self._warned:
            return
        self._warned.add(key)
        self.warn(message)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"Bench(components={len(self.components)}, beams={len(self.beams)}, "
            f"style={self.style.name!r})"
        )
