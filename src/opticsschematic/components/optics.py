"""Passive optics: mirrors, lenses, polarisers, irises, filters, windows, shutters.

Local-coordinate convention for everything in this module: the optical
**aperture lies along the local y axis** and light travels along local +x.
The optic's active surface sits at local x = 0, so ``pos`` is the point the
beam actually hits, and ``angle`` is the physical orientation of the mount.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib.artist import Artist

from ..geometry import BBox
from ..style import Style
from ._draw import (
    Z_BODY,
    Z_FACE,
    circle,
    curved_arrow,
    line,
    poly,
    rect,
)
from .base import Component, TextSpec, register

__all__ = [
    "BeamExpander",
    "Beamsplitter",
    "Iris",
    "Lens",
    "Mirror",
    "NDFilter",
    "Polarizer",
    "Shutter",
    "Waveplate",
    "WedgePlate",
    "Window",
]


# ---------------------------------------------------------------------------
# shared profile helpers
# ---------------------------------------------------------------------------

#: bulge of each lens surface, as a fraction of the semi-diameter
_SAG_FRACTION = 0.22

#: kind -> (left sag sign, right sag sign, right-surface exponent)
#: a positive sag bulges towards +x, negative towards -x
LENS_KINDS: dict[str, tuple[float, float, float]] = {
    "biconvex": (-1.0, 1.0, 2.0),
    "plano_convex": (0.0, 1.0, 2.0),
    "plano_concave": (0.0, -1.0, 2.0),
    "biconcave": (1.0, -1.0, 2.0),
    "achromat": (-1.0, 1.0, 2.0),
    "aspheric": (0.0, 1.0, 3.4),
}


def _surface(x0: float, sag: float, semi: float, exponent: float = 2.0, n: int = 33):
    """Sample one lens surface from ``y = -semi`` to ``y = +semi``.

    A parabolic profile is used rather than a true circular arc: at schematic
    sags the two are indistinguishable, and this cannot produce a degenerate
    arc for a steep surface.
    """
    ys = np.linspace(-semi, semi, n)
    xs = x0 + sag * (1.0 - np.abs(ys / semi) ** exponent)
    return list(zip(xs.tolist(), ys.tolist(), strict=True))


@register("mirror")
@dataclass
class Mirror(Component):
    """A flat mirror: a thin substrate with a reflective face on one side.

    At ``angle=0`` the reflective face is the local ``x=0`` plane, with its
    normal along local ``-x`` and the substrate behind it.  ``angle=45``
    therefore draws a ``\\`` mirror and ``angle=-45`` a ``/`` mirror; rotating
    by 180 degrees puts the coating on the other side of the same surface.

    Parameters
    ----------
    size:
        Clear aperture along the face, mm.
    thickness:
        Substrate thickness, mm.
    flip:
        Draw a flipper-mount indicator (pivot and swing arc) at the base.
    """

    optical_role = "mirror"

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
        pivot_y = -h - self._MOUNT_STEM
        return [
            line([(xc, -h), (xc, pivot_y)], style, color="housing", lw=style.lw_normal),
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


@register("lens")
@dataclass
class Lens(Component):
    """A lens, drawn from its profile so the variant is readable at a glance.

    Parameters
    ----------
    diameter:
        Clear aperture, mm.
    kind:
        One of ``plano_convex``, ``biconvex``, ``plano_concave``,
        ``biconcave``, ``achromat`` (drawn with a cement line) or
        ``aspheric`` (asymmetric profile).
    thickness:
        Body thickness at the rim, mm.  Widened automatically when a concave
        surface would otherwise eat through the centre.
    """

    optical_role = "transmissive"

    diameter: float = 25.4
    variant: str = "plano_convex"
    thickness: float = 4.0

    #: YAML keys accepted as an alias for ``variant`` (``kind`` names the
    #: component type, so the lens profile needs its own key)
    VARIANT_ALIASES = ("lens_kind", "profile")
    EXTRA_KEYS = ("controller", "lens_kind", "profile")

    def __post_init__(self) -> None:
        super().__post_init__()
        for alias in self.VARIANT_ALIASES:
            if alias in self.extra:
                self.variant = self.extra.pop(alias)
        key = str(self.variant).strip().lower()
        if key not in LENS_KINDS:
            raise ValueError(
                f"lens {self.id!r}: unknown lens variant {self.variant!r}; "
                f"expected one of {', '.join(sorted(LENS_KINDS))}"
            )
        self.variant = key

    # -- geometry ----------------------------------------------------------
    @property
    def semi(self) -> float:
        return self.diameter / 2.0

    @property
    def sags(self) -> tuple[float, float, float]:
        left, right, exponent = LENS_KINDS[self.variant]
        s = _SAG_FRACTION * self.semi
        return left * s, right * s, exponent

    @property
    def body_thickness(self) -> float:
        """Rim thickness, widened so a concave surface cannot pinch the centre."""
        left, right, _ = self.sags
        concave = max(0.0, left) + max(0.0, -right)
        return max(self.thickness, 2.0 * concave + 1.0)

    def outline(self) -> list[tuple[float, float]]:
        left, right, exponent = self.sags
        t = self.body_thickness / 2.0
        front = _surface(-t, left, self.semi, 2.0)
        back = _surface(t, right, self.semi, exponent)
        return front + back[::-1]

    def local_patches(self, style: Style) -> list[Artist]:
        artists: list[Artist] = [
            poly(
                self.outline(),
                style,
                face="substrate",
                edge="optic_body",
                lw=style.lw_normal,
                zorder=Z_BODY,
            )
        ]
        if self.variant == "achromat":
            # cement line between the crown and flint elements
            artists.append(
                line(
                    _surface(0.0, -0.3 * self.semi * _SAG_FRACTION, self.semi),
                    style,
                    color="optic_body",
                    lw=style.lw_thin,
                    zorder=Z_FACE,
                )
            )
        return artists

    def local_ports(self) -> dict[str, tuple[float, float]]:
        t = self.body_thickness / 2.0
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "front": (-t, 0.0),
            "back": (t, 0.0),
            "top": (0.0, self.semi),
            "bottom": (0.0, -self.semi),
        }

    def local_bbox(self) -> BBox:
        left, right, _ = self.sags
        t = self.body_thickness / 2.0
        return BBox(-t + min(left, 0.0), -self.semi, t + max(right, 0.0), self.semi)


@dataclass
class _Slab(Component):
    """Shared behaviour for the thin-plate optics (windows, polarisers, filters)."""

    optical_role = "splitter"
    REFLECT_PORTS = ("center", "in", "out", "reflect", "front", "back")

    diameter: float = 25.4
    thickness: float = 3.0

    @property
    def semi(self) -> float:
        return self.diameter / 2.0

    def _slab(self, style: Style, face: str = "substrate", edge: str = "optic_body"):
        t = self.thickness
        return rect((-t / 2.0, -self.semi), t, self.diameter, style, face=face, edge=edge)

    def local_ports(self) -> dict[str, tuple[float, float]]:
        t = self.thickness / 2.0
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "front": (-t, 0.0),
            "back": (t, 0.0),
            "reflect": (0.0, 0.0),
            "top": (0.0, self.semi),
            "bottom": (0.0, -self.semi),
        }

    def local_bbox(self) -> BBox:
        t = self.thickness / 2.0
        return BBox(-t, -self.semi, t, self.semi)

    def local_patches(self, style: Style) -> list[Artist]:  # pragma: no cover - overridden
        return [self._slab(style)]


@register("window")
@dataclass
class Window(_Slab):
    """A plain uncoated slab."""

    thickness: float = 2.5


@register("polarizer")
@dataclass
class Polarizer(_Slab):
    """A polariser, drawn edge-on with a fill that identifies its type.

    Parameters
    ----------
    variant:
        ``wire_grid`` draws the fine parallel wires; ``sheet`` uses a hatch.
    rotatable:
        Draw a rotation indicator, for a polariser in a rotation mount.
    """

    #: the rejected polarisation leaves through an internal interface (a Glan
    #: prism's cement layer, a cube's hypotenuse) that this edge-on drawing
    #: does not show, so a reject arm is not checked against the drawn face
    REFLECT_PORTS = ()

    thickness: float = 3.0
    variant: str = "wire_grid"
    rotatable: bool = False
    wire_pitch: float = 1.6

    def local_patches(self, style: Style) -> list[Artist]:
        artists: list[Artist] = [self._slab(style)]
        t = self.thickness / 2.0
        if self.variant == "wire_grid":
            ys = np.arange(-self.semi + self.wire_pitch, self.semi, self.wire_pitch)
            artists.extend(
                line(
                    [(-t, float(y)), (t, float(y))],
                    style,
                    color="optic_body",
                    lw=style.lw_hairline,
                    zorder=Z_FACE,
                )
                for y in ys
            )
        else:
            artists[0] = rect(
                (-t, -self.semi),
                self.thickness,
                self.diameter,
                style,
                face="substrate",
                edge="optic_body",
            )
            artists.append(
                poly(
                    [(-t, -self.semi), (t, -self.semi), (t, self.semi), (-t, self.semi)],
                    style,
                    face=None,
                    edge="optic_body",
                    lw=style.lw_hairline,
                    hatch="////",
                    zorder=Z_FACE,
                )
            )
        if self.rotatable:
            artists.append(self._rotation_indicator(style))
        return artists

    def _rotation_indicator(self, style: Style) -> Artist:
        y = self.semi + 2.0
        return curved_arrow(
            (-4.0, y),
            (4.0, y),
            style,
            rad=-0.55,
            color="optic_body",
            lw=style.lw_hairline,
            head=1.6,
            zorder=Z_FACE,
        )

    def local_bbox(self) -> BBox:
        box = super().local_bbox()
        if self.rotatable:
            return BBox(min(box.x0, -4.0), box.y0, max(box.x1, 4.0), box.y1 + 5.0)
        return box


@register("waveplate")
@dataclass
class Waveplate(_Slab):
    """A retarder.  ``retardance`` is drawn as a badge on the optic."""

    thickness: float = 3.0
    retardance: str | None = None
    rotatable: bool = False

    def local_patches(self, style: Style) -> list[Artist]:
        t = self.thickness / 2.0
        artists: list[Artist] = [
            self._slab(style),
            poly(
                [(-t, -self.semi), (t, -self.semi), (t, self.semi), (-t, self.semi)],
                style,
                face=None,
                edge="optic_body",
                lw=style.lw_hairline,
                hatch="\\\\\\\\",
                zorder=Z_FACE,
            ),
        ]
        if self.rotatable:
            y = self.semi + 2.0
            artists.append(
                curved_arrow(
                    (-4.0, y),
                    (4.0, y),
                    style,
                    rad=-0.55,
                    color="optic_body",
                    lw=style.lw_hairline,
                    head=1.6,
                    zorder=Z_FACE,
                )
            )
        return artists

    def local_texts(self, style: Style) -> list[TextSpec]:
        if not self.retardance:
            return []
        return [
            TextSpec(
                xy=(0.0, self.semi + 1.5),
                text=str(self.retardance),
                size_token="badge",
                color="text_muted",
                ha="center",
                va="bottom",
            )
        ]

    def local_bbox(self) -> BBox:
        box = super().local_bbox()
        if self.rotatable:
            return BBox(min(box.x0, -4.0), box.y0, max(box.x1, 4.0), box.y1 + 5.0)
        return box


@register("beamsplitter")
@dataclass
class Beamsplitter(_Slab):
    """A parallel plate beamsplitter; the coated face carries a dashed rule.

    Contrast with :class:`~opticsschematic.components.mechanics.WedgePlate`,
    whose non-parallel faces are the visual point.
    """

    thickness: float = 3.0
    ratio: str | None = None

    def local_patches(self, style: Style) -> list[Artist]:
        t = self.thickness / 2.0
        return [
            self._slab(style),
            line(
                [(-t, -self.semi), (-t, self.semi)],
                style,
                color="optic_face",
                lw=style.lw_normal,
                ls=(0, (2.5, 1.5)),
                zorder=Z_FACE,
            ),
        ]

    def local_texts(self, style: Style) -> list[TextSpec]:
        if not self.ratio:
            return []
        return [
            TextSpec(
                xy=(0.0, self.semi + 1.5),
                text=str(self.ratio),
                size_token="badge",
                color="text_muted",
                ha="center",
                va="bottom",
            )
        ]


@register("nd_filter")
@dataclass
class NDFilter(_Slab):
    """A stack of one to three neutral-density slabs.

    Parameters
    ----------
    count:
        Number of filters in the stack.
    od:
        Optical density, drawn as a badge (``"OD 2.0"``).
    """

    thickness: float = 1.8
    count: int = 2
    spacing: float = 2.6
    od: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.count = int(self.count)
        if not 1 <= self.count <= 3:
            raise ValueError(f"nd_filter {self.id!r}: count must be 1, 2 or 3, got {self.count}")

    def _offsets(self) -> list[float]:
        span = (self.count - 1) * self.spacing
        return [-span / 2.0 + i * self.spacing for i in range(self.count)]

    def local_patches(self, style: Style) -> list[Artist]:
        t = self.thickness
        return [
            rect(
                (dx - t / 2.0, -self.semi),
                t,
                self.diameter,
                style,
                face="optic_body",
                edge="optic_face",
                lw=style.lw_hairline,
                alpha=0.45,
            )
            for dx in self._offsets()
        ]

    def local_texts(self, style: Style) -> list[TextSpec]:
        if not self.od:
            return []
        return [
            TextSpec(
                xy=(0.0, self.semi + 1.5),
                text=str(self.od),
                size_token="badge",
                color="text_muted",
                ha="center",
                va="bottom",
            )
        ]

    def local_bbox(self) -> BBox:
        half = (self.count - 1) * self.spacing / 2.0 + self.thickness / 2.0
        return BBox(-half, -self.semi, half, self.semi)


@register("iris")
@dataclass
class Iris(Component):
    """An iris diaphragm: two opposed blades with an aperture between them.

    Parameters
    ----------
    diameter:
        Outer extent of the blades, mm.
    aperture:
        Open gap between the blade tips, mm.
    """

    optical_role = "transmissive"

    diameter: float = 25.4
    aperture: float = 8.0
    thickness: float = 4.5

    def _blade(self, style: Style, sign: float):
        outer = sign * self.diameter / 2.0
        inner = sign * self.aperture / 2.0
        t = self.thickness / 2.0
        return poly(
            [(-t, outer), (t, outer), (t * 0.55, inner), (-t * 0.55, inner)],
            style,
            face="housing",
            edge="housing",
            lw=style.lw_hairline,
        )

    def local_patches(self, style: Style) -> list[Artist]:
        return [self._blade(style, 1.0), self._blade(style, -1.0)]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        return {
            "center": (0.0, 0.0),
            "in": (0.0, 0.0),
            "out": (0.0, 0.0),
            "top": (0.0, self.diameter / 2.0),
            "bottom": (0.0, -self.diameter / 2.0),
        }

    def local_bbox(self) -> BBox:
        t = self.thickness / 2.0
        return BBox(-t, -self.diameter / 2.0, t, self.diameter / 2.0)


@register("shutter")
@dataclass
class Shutter(Component):
    """A shutter: a housing with an aperture and a blade across it.

    ``controller`` is appended to the label block as a third line, which is
    how a shutter and its drive electronics stay associated in the figure and
    in the parts table.
    """

    optical_role = "transmissive"

    size: tuple[float, float] = (10.0, 28.0)
    aperture: float = 11.0
    controller: str | None = None
    open_: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        self.size = (float(self.size[0]), float(self.size[1]))

    def local_patches(self, style: Style) -> list[Artist]:
        w, h = self.size
        r = self.aperture / 2.0
        artists: list[Artist] = [
            rect((-w / 2.0, -h / 2.0), w, h, style, face="housing", edge="housing"),
            circle((0.0, 0.0), r, style, face="background", edge="housing", lw=style.lw_hairline),
        ]
        if not self.open_:
            artists.append(
                poly(
                    [(-w / 2.0, -r * 0.15), (w / 2.0, -r * 0.15), (w / 2.0, -r), (-w / 2.0, -r)],
                    style,
                    face="optic_body",
                    edge="housing",
                    lw=style.lw_hairline,
                    zorder=Z_FACE,
                )
            )
            artists.append(
                circle(
                    (-w / 2.0 + 1.0, -r),
                    0.9,
                    style,
                    face="substrate",
                    edge="housing",
                    lw=style.lw_hairline,
                    zorder=Z_FACE + 0.1,
                )
            )
        return artists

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


@register("wedge_plate")
@dataclass
class WedgePlate(Component):
    """A wedged pick-off plate: two *non-parallel* faces.

    The non-parallelism is the whole point -- it is what stops the two surface
    reflections from overlapping, and what distinguishes this part from a
    plain beamsplitter -- so the wedge angle is drawn exaggerated.

    Ports ``r1`` and ``r2`` are the front- and back-surface reflections.
    """

    optical_role = "splitter"
    #: only the front surface is checked: the back-surface reflection (r2)
    #: passes through the glass twice and is drawn exaggerated on purpose
    REFLECT_PORTS = ("in", "r1")

    diameter: float = 25.4
    thickness: float = 5.0
    wedge_deg: float = 9.0

    @property
    def semi(self) -> float:
        return self.diameter / 2.0

    def _back_offsets(self) -> tuple[float, float]:
        """Back-face x at ``+semi`` and ``-semi``."""
        drop = self.semi * np.tan(np.radians(self.wedge_deg))
        return self.thickness - drop, self.thickness + drop

    def local_patches(self, style: Style) -> list[Artist]:
        top, bottom = self._back_offsets()
        return [
            poly(
                [(0.0, -self.semi), (0.0, self.semi), (top, self.semi), (bottom, -self.semi)],
                style,
                face="substrate",
                edge="optic_body",
                lw=style.lw_normal,
            ),
            line(
                [(0.0, -self.semi), (0.0, self.semi)],
                style,
                color="optic_face",
                lw=style.lw_thin,
                zorder=Z_FACE,
            ),
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        top, bottom = self._back_offsets()
        back = (top + bottom) / 2.0
        return {
            "center": (back / 2.0, 0.0),
            "in": (0.0, 0.0),
            "out": (back, 0.0),
            "r1": (0.0, 0.0),
            "r2": (back, 0.0),
            "top": (0.0, self.semi),
            "bottom": (0.0, -self.semi),
        }

    def local_bbox(self) -> BBox:
        top, bottom = self._back_offsets()
        return BBox(0.0, -self.semi, max(top, bottom), self.semi)


@register("beam_expander")
@dataclass
class BeamExpander(Component):
    """A Galilean beam expander: a stepped housing over a negative and a
    positive element, with the magnification on a badge.

    Parameters
    ----------
    magnification:
        Drawn as ``"5x"``.  A bare number is formatted for you.
    length:
        Housing length along the optical axis, mm.
    input_diameter / output_diameter:
        Barrel diameters at the two ends, mm.
    """

    optical_role = "transmissive"

    magnification: float | str | None = None
    length: float = 62.0
    input_diameter: float = 14.0
    output_diameter: float = 34.0
    wall: float = 3.0

    @property
    def _split(self) -> float:
        """Where the small barrel steps up to the large one."""
        return self.length * 0.34

    def local_patches(self, style: Style) -> list[Artist]:
        li, lo = self._split, self.length - self._split
        hi = self.input_diameter / 2.0 + self.wall
        ho = self.output_diameter / 2.0 + self.wall
        artists: list[Artist] = [
            rect(
                (0.0, -hi),
                li,
                2 * hi,
                style,
                face="substrate",
                edge="housing",
                lw=style.lw_normal,
                zorder=Z_BODY - 0.5,
            ),
            rect(
                (li, -ho),
                lo,
                2 * ho,
                style,
                face="substrate",
                edge="housing",
                lw=style.lw_normal,
                zorder=Z_BODY - 0.5,
            ),
        ]
        # negative element at the input, positive element at the output
        neg = Lens(
            id=f"{self.id}__neg", variant="biconcave", diameter=self.input_diameter, thickness=1.6
        )
        pos = Lens(
            id=f"{self.id}__pos", variant="biconvex", diameter=self.output_diameter, thickness=3.0
        )
        for lens, x in ((neg, li * 0.55), (pos, self.length - lo * 0.3)):
            for patch in lens.local_patches(style):
                patch.set_xy(np.asarray(patch.get_xy()) + np.array([x, 0.0]))
                patch.set_zorder(Z_BODY)
                artists.append(patch)
        return artists

    def local_texts(self, style: Style) -> list[TextSpec]:
        if self.magnification in (None, ""):
            return []
        mag = self.magnification
        text = f"{mag:g}x" if isinstance(mag, (int, float)) else str(mag)
        ho = self.output_diameter / 2.0 + self.wall
        return [
            TextSpec(
                xy=(self.length / 2.0, ho),
                offset_pt=(0.0, 1.5),
                text=text,
                size_token="badge",
                color="text_muted",
                ha="center",
                va="bottom",
                zorder=Z_FACE + 1.0,
            )
        ]

    def local_ports(self) -> dict[str, tuple[float, float]]:
        return {
            "center": (self.length / 2.0, 0.0),
            "in": (0.0, 0.0),
            "out": (self.length, 0.0),
            "top": (self.length / 2.0, self.output_diameter / 2.0 + self.wall),
            "bottom": (self.length / 2.0, -(self.output_diameter / 2.0 + self.wall)),
        }

    def local_bbox(self) -> BBox:
        ho = self.output_diameter / 2.0 + self.wall
        return BBox(0.0, -ho, self.length, ho)
