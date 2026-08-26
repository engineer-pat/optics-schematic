"""Passive optics: mirrors, lenses, polarisers, irises, filters, wedges, expanders.

Local-coordinate convention for everything in this module: the optical
**aperture lies along the local y axis** and light travels along local +x.
The optic's active surface sits at local x = 0, so ``pos`` is the point the
beam actually hits, and ``angle`` is the physical orientation of the mount.
"""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.artist import Artist

from ..geometry import BBox
from ..style import Style
from ._draw import Z_BODY, Z_FACE, curved_arrow, line, poly, rect
from .base import Component, TextSpec, register

__all__ = ["Mirror"]


@register("mirror")
@dataclass
class Mirror(Component):
    """A flat mirror: a thin substrate with a reflective face on one side.

    At ``angle=0`` the reflective face is the local ``x=0`` plane, with its
    normal pointing along local ``-x``; the substrate lies behind it.  A beam
    arriving from the left at ``angle=45`` therefore leaves downwards.

    Parameters
    ----------
    size:
        Clear aperture along the face, mm.
    thickness:
        Substrate thickness, mm.
    flip:
        Draw a flipper-mount indicator (pivot and swing arc) at the base.
    """

    size: float = 25.4
    thickness: float = 5.0
    flip: bool = False

    _MOUNT_STEM = 3.0

    def local_patches(self, style: Style) -> list[Artist]:
        h = self.size / 2.0
        t = self.thickness
        artists: list[Artist] = [
            rect((0.0, -h), t, self.size, style, face="substrate", edge="optic_body"),
            line([(0.0, -h), (0.0, h)], style, color="optic_face", lw=style.lw_thick),
        ]
        if self.flip:
            artists.extend(self._flipper_patches(style))
        return artists

    def _flipper_patches(self, style: Style) -> list[Artist]:
        """Pivot bracket and swing arc marking a flip-in mount."""
        h = self.size / 2.0
        xc = self.thickness / 2.0
        stem = self._MOUNT_STEM
        pivot_y = -h - stem
        return [
            line(
                [(xc, -h), (xc, pivot_y)],
                style,
                color="housing",
                lw=style.lw_normal,
            ),
            poly(
                [
                    (xc - 3.0, pivot_y),
                    (xc + 3.0, pivot_y),
                    (xc + 3.0, pivot_y - 1.6),
                    (xc - 3.0, pivot_y - 1.6),
                ],
                style,
                face="housing",
                edge="housing",
                zorder=Z_BODY,
            ),
            curved_arrow(
                (xc - 7.0, pivot_y + 2.0),
                (xc + 7.0, pivot_y + 2.0),
                style,
                rad=-0.55,
                color="optic_body",
                lw=style.lw_hairline,
                head=1.6,
                zorder=Z_FACE,
            ),
        ]

    def local_texts(self, style: Style) -> list[TextSpec]:
        return []

    def local_ports(self) -> dict[str, tuple[float, float]]:
        h = self.size / 2.0
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "reflect": (0.0, 0.0),
            "face": (0.0, 0.0),
            "back": (self.thickness, 0.0),
            "top": (self.thickness / 2.0, h),
            "bottom": (self.thickness / 2.0, -h),
        }

    def local_bbox(self) -> BBox:
        h = self.size / 2.0
        low = -h - (self._MOUNT_STEM + 2.0) if self.flip else -h
        return BBox(-0.6, low, self.thickness, h)
