"""Named colour/size tokens and the three presets.

Nothing in the drawing code names a raw colour: components ask for tokens such
as ``optic_body`` or ``beam_weak`` and the active :class:`Style` resolves them.
That is what makes a bench re-renderable for print, slides or debugging without
touching the bench description.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from typing import Any

__all__ = ["Style", "FIGURE_WIDTHS_MM", "resolve_width_mm"]

#: Journal-ish column widths in millimetres.
FIGURE_WIDTHS_MM: dict[str, float] = {
    "single": 88.0,
    "onehalf": 120.0,
    "double": 180.0,
}


def resolve_width_mm(width_mm: float | str) -> float:
    """Turn ``"double"`` / ``180`` into a width in millimetres."""
    if isinstance(width_mm, str):
        key = width_mm.strip().lower()
        if key not in FIGURE_WIDTHS_MM:
            raise ValueError(
                f"unknown figure width {width_mm!r}; "
                f"expected a number of mm or one of {', '.join(FIGURE_WIDTHS_MM)}"
            )
        return FIGURE_WIDTHS_MM[key]
    w = float(width_mm)
    if w <= 0:
        raise ValueError(f"figure width must be positive, got {width_mm!r}")
    return w


_PUBLICATION_COLORS: dict[str, str] = {
    "beam": "#c0392b",
    "beam_weak": "#d98880",
    "optic_face": "#1a1a1a",
    "optic_body": "#7f8c8d",
    "substrate": "#dfe4e6",
    "housing": "#4d5656",
    "stage": "#95a5a6",
    "accent": "#1f6fb2",
    "text": "#111111",
    "text_muted": "#5d6d7e",
    "leader": "#95a5a6",
    "grid": "#d5dbdb",
    "warning": "#e67e22",
    "background": "#ffffff",
}


@dataclass
class Style:
    """Colour tokens, line weights (pt) and font sizes (pt) for one rendering.

    Font sizes are in points and the figure is created at its true physical
    size, so type lands at the size stated here in the final document.
    """

    name: str = "publication"
    colors: dict[str, str] = field(default_factory=lambda: deepcopy(_PUBLICATION_COLORS))

    # line weights, points
    lw_hairline: float = 0.4
    lw_thin: float = 0.6
    lw_normal: float = 0.9
    lw_thick: float = 1.4
    lw_beam: float = 1.5
    lw_beam_weak: float = 0.7
    lw_leader: float = 0.4

    # font sizes, points
    fs_label: float = 8.0
    fs_part: float = 7.0
    fs_annotation: float = 8.0
    fs_id: float = 6.0
    fs_badge: float = 6.5
    font_family: str | None = None

    # layout, millimetres
    margin_mm: float = 12.0
    label_offset_mm: float = 7.0
    label_line_spacing: float = 1.15
    leader_threshold: float = 8.0
    label_pad_mm: float = 1.2

    # breadboard grid
    grid: bool = False
    grid_pitch: float = 25.0
    grid_marker_size: float = 0.7

    # draft aids
    show_ids: bool = False
    show_coords: bool = False
    show_overlaps: bool = False
    show_extents: bool = False
    show_carried: bool = False

    # dash patterns
    dash_conditional: tuple[float, float] = (3.5, 2.0)
    dash_umbilical: tuple[float, float] = (1.5, 1.5)

    # output
    text_as_paths: bool = False
    dpi: float = 300.0

    # -- colour resolution ------------------------------------------------
    def color(self, token: str | None, default: str = "#000000") -> str:
        """Resolve a colour token; unknown values pass through as raw colours.

        That pass-through is deliberate: ``color: "#ff00ff"`` in a YAML file
        still works, but the presets stay the recommended path.
        """
        if token is None:
            return default
        return self.colors.get(token, token)

    # -- presets ----------------------------------------------------------
    @classmethod
    def publication(cls, **overrides: Any) -> Style:
        """Greyscale bodies, one accent for beams, hairline rules, no grid."""
        return cls(name="publication", **overrides)

    @classmethod
    def slide(cls, **overrides: Any) -> Style:
        """Heavier lines, larger type, higher contrast for projection."""
        colors = deepcopy(_PUBLICATION_COLORS)
        colors.update(
            {
                "beam": "#e02020",
                "beam_weak": "#f08a8a",
                "optic_body": "#566573",
                "substrate": "#eaeded",
                "accent": "#1a5fb4",
                "text": "#000000",
                "text_muted": "#34495e",
            }
        )
        base = {
            "name": "slide",
            "colors": colors,
            "lw_hairline": 0.8,
            "lw_thin": 1.1,
            "lw_normal": 1.6,
            "lw_thick": 2.4,
            "lw_beam": 2.6,
            "lw_beam_weak": 1.3,
            "lw_leader": 0.8,
            "fs_label": 12.0,
            "fs_part": 10.0,
            "fs_annotation": 12.0,
            "fs_id": 9.0,
            "fs_badge": 10.0,
            "label_offset_mm": 9.0,
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def draft(cls, **overrides: Any) -> Style:
        """Grid on, component ids shown, coordinates in the corner, overlaps flagged."""
        base = {
            "name": "draft",
            "grid": True,
            "show_ids": True,
            "show_coords": True,
            "show_overlaps": True,
            "show_carried": True,
        }
        base.update(overrides)
        return cls(**base)

    #: preset name -> constructor
    PRESETS = ("publication", "slide", "draft")

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> Style:
        key = str(name).strip().lower()
        if key not in cls.PRESETS:
            raise ValueError(
                f"unknown style preset {name!r}; expected one of {', '.join(cls.PRESETS)}"
            )
        return getattr(cls, key)(**overrides)

    # -- (de)serialisation -------------------------------------------------
    @classmethod
    def from_dict(cls, data: dict[str, Any] | str | None) -> Style:
        """Build a style from a preset name and/or a dict of token overrides.

        ``{"preset": "slide", "colors": {"beam": "#0057b7"}, "fs_label": 9}``
        """
        if data is None:
            return cls.publication()
        if isinstance(data, str):
            return cls.preset(data)
        data = dict(data)
        preset = data.pop("preset", None) or data.pop("name", None) or "publication"
        style = cls.preset(str(preset))

        known = {f.name for f in fields(cls)}
        colors = data.pop("colors", None)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"unknown style option(s): {', '.join(unknown)}; "
                f"valid options are {', '.join(sorted(known - {'colors', 'name'}))}"
            )
        for key, value in data.items():
            setattr(style, key, value)
        if colors:
            if not isinstance(colors, dict):
                raise ValueError("style 'colors' must be a mapping of token -> colour")
            style.colors.update({str(k): str(v) for k, v in colors.items()})
        return style

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def replace(self, **overrides: Any) -> Style:
        """A copy with some fields changed."""
        data = self.to_dict()
        data.update(overrides)
        return Style(**data)
