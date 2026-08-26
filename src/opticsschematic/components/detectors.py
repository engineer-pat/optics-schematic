"""Where the light ends up: cameras, energy meters, beam stops and samples.

Same local convention as the optics: light arrives travelling along local
``+x``, so a detector's sensitive face is at local ``x = 0`` and its body
extends towards ``+x``.
"""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.artist import Artist

from ..geometry import BBox
from ..style import Style
from ._draw import Z_BODY, Z_FACE, double_arrow, line, poly, rect
from .base import Component, TextSpec, register

__all__ = ["BeamStop", "Camera", "EnergyMeter", "Sample"]


@register("beam_stop")
@dataclass
class BeamStop(Component):
    """A beam dump: a dark block with a wedge notch facing the incoming beam."""

    size: tuple[float, float] = (9.0, 20.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.size = (float(self.size[0]), float(self.size[1]))

    def local_patches(self, style: Style) -> list[Artist]:
        w, h = self.size
        return [
            poly(
                [(0.0, -h / 2.0), (w * 0.45, 0.0), (0.0, h / 2.0), (w, h / 2.0), (w, -h / 2.0)],
                style,
                face="optic_face",
                edge="optic_face",
                lw=style.lw_hairline,
            )
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        w, h = self.size
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "dump": (0.0, 0.0),
            "back": (w, 0.0),
            "top": (w / 2.0, h / 2.0),
            "bottom": (w / 2.0, -h / 2.0),
        }

    def local_bbox(self) -> BBox:
        w, h = self.size
        return BBox(0.0, -h / 2.0, w, h / 2.0)


@register("camera")
@dataclass
class Camera(Component):
    """A camera: a body with a lens snout facing the beam.

    Parameters
    ----------
    size:
        Body ``(length, height)`` in mm.
    snout:
        Length of the lens barrel in front of the body.
    travel:
        Axis label for a translating camera (an M-squared scan).  Draws a
        double-headed arrow along the local x axis beneath the body.
    """

    size: tuple[float, float] = (26.0, 24.0)
    snout: float = 7.0
    snout_height: float = 12.0
    travel: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.size = (float(self.size[0]), float(self.size[1]))

    def local_patches(self, style: Style) -> list[Artist]:
        w, h = self.size
        sh = self.snout_height / 2.0
        artists: list[Artist] = [
            rect((self.snout, -h / 2.0), w, h, style, face="housing", edge="housing"),
            rect(
                (0.0, -sh),
                self.snout,
                self.snout_height,
                style,
                face="optic_body",
                edge="housing",
                lw=style.lw_hairline,
            ),
            line(
                [(0.0, -sh), (0.0, sh)],
                style,
                color="optic_face",
                lw=style.lw_normal,
                zorder=Z_FACE,
            ),
        ]
        if self.travel:
            y = -h / 2.0 - 4.0
            artists.append(
                double_arrow(
                    (self.snout, y),
                    (self.snout + w, y),
                    style,
                    color="stage",
                    lw=style.lw_thin,
                    head=2.0,
                )
            )
        return artists

    def local_texts(self, style: Style) -> list[TextSpec]:
        if not self.travel:
            return []
        w, h = self.size
        return [
            TextSpec(
                xy=(self.snout + w / 2.0, -h / 2.0 - 5.5),
                text=str(self.travel),
                size_token="badge",
                color="text_muted",
                ha="center",
                va="top",
            )
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        w, h = self.size
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "body": (self.snout + w / 2.0, 0.0),
            "back": (self.snout + w, 0.0),
            "top": (self.snout + w / 2.0, h / 2.0),
            "bottom": (self.snout + w / 2.0, -h / 2.0),
        }

    def local_bbox(self) -> BBox:
        w, h = self.size
        low = -h / 2.0 - (7.0 if self.travel else 0.0)
        return BBox(0.0, low, self.snout + w, h / 2.0)


@register("energy_meter")
@dataclass
class EnergyMeter(Component):
    """A pyroelectric/thermal head: an absorbing puck on a short stem."""

    head_diameter: float = 22.0
    head_depth: float = 8.0
    body: tuple[float, float] = (12.0, 14.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.body = (float(self.body[0]), float(self.body[1]))

    def local_patches(self, style: Style) -> list[Artist]:
        r = self.head_diameter / 2.0
        d = self.head_depth
        bw, bh = self.body
        return [
            poly(
                [(0.0, -r), (0.0, r), (d, r * 0.62), (d, -r * 0.62)],
                style,
                face="optic_body",
                edge="housing",
            ),
            line(
                [(0.0, -r), (0.0, r)],
                style,
                color="optic_face",
                lw=style.lw_thick,
                zorder=Z_FACE,
            ),
            rect(
                (d, -bh / 2.0),
                bw,
                bh,
                style,
                face="housing",
                edge="housing",
                zorder=Z_BODY - 0.1,
            ),
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        r = self.head_diameter / 2.0
        bw, _ = self.body
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "back": (self.head_depth + bw, 0.0),
            "top": (0.0, r),
            "bottom": (0.0, -r),
        }

    def local_bbox(self) -> BBox:
        r = self.head_diameter / 2.0
        bw, bh = self.body
        return BBox(0.0, -max(r, bh / 2.0), self.head_depth + bw, max(r, bh / 2.0))


@register("sample")
@dataclass
class Sample(Component):
    """The device under test, drawn in the accent colour so it reads first."""

    size: tuple[float, float] = (3.5, 22.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.size = (float(self.size[0]), float(self.size[1]))

    def local_patches(self, style: Style) -> list[Artist]:
        w, h = self.size
        return [
            rect(
                (-w / 2.0, -h / 2.0),
                w,
                h,
                style,
                face="accent",
                edge="accent",
                lw=style.lw_hairline,
            )
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        w, h = self.size
        return {
            "center": (0.0, 0.0),
            "in": (-w / 2.0, 0.0),
            "out": (w / 2.0, 0.0),
            "top": (0.0, h / 2.0),
            "bottom": (0.0, -h / 2.0),
        }

    def local_bbox(self) -> BBox:
        w, h = self.size
        return BBox(-w / 2.0, -h / 2.0, w / 2.0, h / 2.0)
