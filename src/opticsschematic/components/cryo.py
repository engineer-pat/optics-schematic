"""An optical cryostat drawn in section, with the sample mount inside it.

The older :class:`~opticsschematic.components.mechanics.Dewar` is a circle with
a window arc: enough to say "the device is cold".  :class:`Cryostat` is for the
figure that has to say *how* it is mounted -- vacuum shroud, entrance window,
radiation shield and its aperture, cold finger, sample block, chip carrier and
sample -- and can dimension any of it.

Local frame: the beam enters along local ``+x`` through the window on the
``-x`` side; the cold finger comes in from ``+x``.  Rotate the component to
point the window anywhere.

Every feature is a port, so a :class:`~opticsschematic.components.dimension.Dimension`
elsewhere on the bench can measure to it (``"cryo:sample"``), and the
``dimensions`` key draws the common internal callouts by name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from matplotlib.artist import Artist

from ..geometry import BBox, Vec2
from ..style import Style
from ._draw import Z_BODY, Z_FACE, arc, hatched_rect, line, rect, wedge
from .base import Component, TextSpec, register
from .dimension import ALONG, dimension_artists

__all__ = ["CRYOSTAT_DIMENSIONS", "Cryostat"]

#: name -> (start port, end port, along, default offset in mm)
#: offsets are in the local frame; the window is at -x and the sample faces it
CRYOSTAT_DIMENSIONS: dict[str, tuple[str, str, str, float]] = {
    "window_to_sample": ("window_inner", "sample", "x", 0.0),
    "window_outer_to_sample": ("window", "sample", "x", 0.0),
    "shield_to_sample": ("shield_window", "sample", "x", 0.0),
    "sample_height": ("sample_bottom", "sample_top", "y", 0.0),
    "sample_offset": ("axis_at_sample", "sample", "y", 0.0),
    "sample_thickness": ("sample", "sample_back", "x", 0.0),
    "carrier_thickness": ("carrier", "carrier_back", "x", 0.0),
    "mount_thickness": ("mount_face", "mount_back", "x", 0.0),
    "window_aperture": ("window_bottom", "window_top", "y", 0.0),
    "shield_aperture": ("shield_window_bottom", "shield_window_top", "y", 0.0),
}


@register("cryostat")
@dataclass
class Cryostat(Component):
    """An optical cryostat in section: shroud, window, shield, cold finger and sample mount.

    Parameters
    ----------
    shape:
        ``round`` (a cylindrical shroud seen from above) or ``rect``.
    radius / size:
        Shroud outer radius (``round``) or ``[width, height]`` (``rect``), mm.
    wall:
        Shroud wall thickness, mm.
    window_aperture / window_thickness:
        Clear aperture and thickness of the entrance window, mm.
    shield:
        Draw the radiation shield.  ``shield_gap`` is its spacing inside the
        shroud wall, ``shield_aperture`` the opening that faces the window, and
        ``shield_window`` puts a cold window (or filter) in that opening.
    cold_finger_width:
        Width of the cold finger coming in from the back wall, mm.
    mount_size / carrier_size / sample_size:
        ``[thickness, height]`` of the sample block, the chip carrier or
        spacer between block and sample (``null`` for none), and the sample.
    sample_x:
        Local x of the sample's front face; 0 puts it at the shroud centre.
    sample_offset:
        Lateral offset of the sample centre from the optical axis, mm.
    sample_label:
        Short text drawn beside the sample, inside the cryostat (``"ROIC"``).
    dimensions:
        Built-in callouts to draw, by name (see :data:`CRYOSTAT_DIMENSIONS`),
        or as mappings ``{name, offset, text, value}`` or
        ``{from, to, along, offset, text}`` between any two of this
        component's ports.
    dim_fmt:
        Format for measured values (default ``"{:.1f} mm"``).
    dim_spacing:
        Distance between stacked callouts, mm.  Raise it if the values collide
        at a small figure width.
    """

    shape: str = "round"
    radius: float = 60.0
    size: tuple[float, float] = (110.0, 100.0)
    wall: float = 3.0
    window_aperture: float = 30.0
    window_thickness: float = 3.0
    shield: bool = True
    shield_gap: float = 7.0
    shield_aperture: float = 18.0
    shield_window: bool = False
    cold_finger_width: float = 14.0
    mount_size: tuple[float, float] = (8.0, 34.0)
    carrier_size: tuple[float, float] | None = (2.5, 22.0)
    sample_size: tuple[float, float] = (1.2, 10.0)
    sample_x: float = 0.0
    sample_offset: float = 0.0
    sample_label: str | None = None
    dimensions: list[Any] = field(default_factory=list)
    dim_fmt: str = "{:.1f} mm"
    dim_spacing: float = 9.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.shape not in ("round", "rect"):
            raise ValueError(
                f"cryostat {self.id!r}: shape must be 'round' or 'rect', got {self.shape!r}"
            )
        self.size = (float(self.size[0]), float(self.size[1]))
        self.mount_size = (float(self.mount_size[0]), float(self.mount_size[1]))
        self.sample_size = (float(self.sample_size[0]), float(self.sample_size[1]))
        if self.carrier_size is not None:
            self.carrier_size = (float(self.carrier_size[0]), float(self.carrier_size[1]))
        if isinstance(self.dimensions, (str, dict)):
            self.dimensions = [self.dimensions]
        self.dimensions = list(self.dimensions or [])
        self._check_dimensions()
        if self.inner_half_x <= self.window_thickness or self.shield_half_x <= 0:
            raise ValueError(f"cryostat {self.id!r}: wall and shield_gap leave no room inside")

    # -- frame --------------------------------------------------------------
    @property
    def half_x(self) -> float:
        return self.radius if self.shape == "round" else self.size[0] / 2.0

    @property
    def half_y(self) -> float:
        return self.radius if self.shape == "round" else self.size[1] / 2.0

    @property
    def inner_half_x(self) -> float:
        return self.half_x - self.wall

    @property
    def shield_half_x(self) -> float:
        return self.inner_half_x - self.shield_gap

    @property
    def shield_half_y(self) -> float:
        return self.half_y - self.wall - self.shield_gap

    def _x_stack(self) -> dict[str, float]:
        """Local x of each face, from the sample front back to the cold finger."""
        sx = float(self.sample_x)
        st = self.sample_size[0]
        ct = self.carrier_size[0] if self.carrier_size else 0.0
        mt = self.mount_size[0]
        return {
            "sample": sx,
            "sample_back": sx + st,
            "carrier": sx + st,
            "carrier_back": sx + st + ct,
            "mount_face": sx + st + ct,
            "mount_back": sx + st + ct + mt,
        }

    # -- ports ----------------------------------------------------------------
    def local_ports(self) -> dict[str, tuple[float, float]]:
        hx, hy = self.half_x, self.half_y
        xs = self._x_stack()
        sy = float(self.sample_offset)
        sh = self.sample_size[1] / 2.0
        wa = self.window_aperture / 2.0
        sa = self.shield_aperture / 2.0
        ports = {
            "center": (0.0, 0.0),
            "in": (-hx, 0.0),
            "out": (hx, 0.0),
            "top": (0.0, hy),
            "bottom": (0.0, -hy),
            # the entrance window: outer face, inner face, aperture edges
            "window": (-hx, 0.0),
            "window_inner": (-hx + self.window_thickness, 0.0),
            "window_top": (-hx, wa),
            "window_bottom": (-hx, -wa),
            # the radiation shield opening
            "shield_window": (-self.shield_half_x, 0.0),
            "shield_window_top": (-self.shield_half_x, sa),
            "shield_window_bottom": (-self.shield_half_x, -sa),
            # the sample stack, front to back; "sample" is where the beam lands
            "sample": (xs["sample"], sy),
            "sample_back": (xs["sample_back"], sy),
            "sample_top": (xs["sample"], sy + sh),
            "sample_bottom": (xs["sample"], sy - sh),
            "axis_at_sample": (xs["sample"], 0.0),
            "mount_top": (xs["mount_face"], self.mount_size[1] / 2.0),
            "mount_bottom": (xs["mount_face"], -self.mount_size[1] / 2.0),
            "mount_face": (xs["mount_face"], 0.0),
            "mount_back": (xs["mount_back"], 0.0),
            "cold_finger": (hx, 0.0),
        }
        if self.carrier_size:
            ports["carrier"] = (xs["carrier"], sy)
            ports["carrier_back"] = (xs["carrier_back"], sy)
        return ports

    def local_bbox(self) -> BBox:
        box = BBox(-self.half_x, -self.half_y, self.half_x, self.half_y)
        for p in self._dimension_points():
            box = box.union(BBox(p.x, p.y, p.x, p.y))
        return box

    # -- drawing --------------------------------------------------------------
    def local_patches(self, style: Style) -> list[Artist]:
        artists = self._shroud(style)
        if self.shield:
            artists += self._shield(style)
        artists += self._mount(style)
        artists += self._dimension_drawing(style)[0]
        return artists

    def _shroud(self, style: Style) -> list[Artist]:
        hx, hy, w = self.half_x, self.half_y, self.wall
        wa = self.window_aperture / 2.0
        lip = wa + w  # the flat window flange spans the aperture plus a wall each side
        out: list[Artist] = []
        if self.shape == "round":
            r = self.radius
            # cut the wall at the aperture edge; the flange lips cover the cut
            gap = math.degrees(math.asin(min(wa / r, 0.99)))
            out.append(
                wedge(
                    (0.0, 0.0),
                    r,
                    -180.0 + gap,
                    180.0 - gap,
                    style,
                    face="housing",
                    edge="housing",
                    lw=style.lw_hairline,
                    width=w,
                    zorder=Z_BODY - 1.0,
                )
            )
            # flange: fills from the flat window plane to where the wall resumes
            x_end = -math.sqrt(max(r**2 - wa**2, 0.0)) + w
        else:
            out += [
                rect(
                    (-hx, hy - w),
                    2 * hx,
                    w,
                    style,
                    face="housing",
                    edge="housing",
                    zorder=Z_BODY - 1.0,
                ),
                rect(
                    (-hx, -hy),
                    2 * hx,
                    w,
                    style,
                    face="housing",
                    edge="housing",
                    zorder=Z_BODY - 1.0,
                ),
                rect(
                    (hx - w, -hy),
                    w,
                    2 * hy,
                    style,
                    face="housing",
                    edge="housing",
                    zorder=Z_BODY - 1.0,
                ),
                rect(
                    (-hx, lip),
                    w,
                    hy - lip,
                    style,
                    face="housing",
                    edge="housing",
                    zorder=Z_BODY - 1.0,
                ),
                rect(
                    (-hx, -hy),
                    w,
                    hy - lip,
                    style,
                    face="housing",
                    edge="housing",
                    zorder=Z_BODY - 1.0,
                ),
            ]
            x_end = -hx + w
        for sign in (1.0, -1.0):
            y0 = wa if sign > 0 else -lip
            out.append(
                rect(
                    (-hx, y0),
                    x_end + hx,
                    w,
                    style,
                    face="housing",
                    edge="housing",
                    zorder=Z_BODY - 1.0,
                )
            )
        out.append(
            rect(
                (-hx, -wa),
                self.window_thickness,
                2 * wa,
                style,
                face="substrate",
                edge="optic_body",
                lw=style.lw_thin,
                zorder=Z_BODY,
            )
        )
        return out

    def _shield(self, style: Style) -> list[Artist]:
        sx, sy = self.shield_half_x, self.shield_half_y
        sa = self.shield_aperture / 2.0
        kw = {
            "color": "optic_body",
            "lw": style.lw_thin,
            "ls": (0, (3.0, 1.6)),
            "zorder": Z_BODY - 0.8,
        }
        out: list[Artist] = []
        if self.shape == "round":
            gap = math.degrees(math.asin(min(sa / sx, 0.99)))
            out.append(
                arc(
                    (0.0, 0.0), 2 * sx, 2 * sx, style, theta1=-180.0 + gap, theta2=180.0 - gap, **kw
                )
            )
            x_open = -math.sqrt(max(sx**2 - sa**2, 0.0))
            for sign in (1.0, -1.0):
                out.append(line([(x_open, sign * sa), (-sx, sign * sa)], style, **kw))
        else:
            pts = [(-sx, sa), (-sx, sy), (sx, sy), (sx, -sy), (-sx, -sy), (-sx, -sa)]
            out.append(line(pts, style, **kw))
        if self.shield_window:
            out.append(
                rect(
                    (-sx - 0.6, -sa),
                    1.2,
                    2 * sa,
                    style,
                    face="substrate",
                    edge="optic_body",
                    lw=style.lw_hairline,
                    zorder=Z_BODY,
                )
            )
        return out

    def _mount(self, style: Style) -> list[Artist]:
        xs = self._x_stack()
        sy = float(self.sample_offset)
        cw = self.cold_finger_width / 2.0
        mt, mh = self.mount_size
        out: list[Artist] = [
            # cold finger: from the back of the block to the shroud's back wall
            rect(
                (xs["mount_back"], -cw),
                max(self.inner_half_x - xs["mount_back"], 0.0),
                2 * cw,
                style,
                face="stage",
                edge="optic_body",
                lw=style.lw_thin,
                zorder=Z_BODY - 0.5,
            ),
            # sample block, hatched as a section through solid metal
            hatched_rect(
                (xs["mount_face"], -mh / 2.0),
                mt,
                mh,
                style,
                hatch="////",
                face="substrate",
                edge="optic_body",
                lw=style.lw_thin,
                zorder=Z_BODY,
            ),
        ]
        if self.carrier_size:
            ct, ch = self.carrier_size
            out.append(
                rect(
                    (xs["carrier"], sy - ch / 2.0),
                    ct,
                    ch,
                    style,
                    face="housing",
                    edge="housing",
                    lw=style.lw_hairline,
                    zorder=Z_BODY + 0.1,
                )
            )
        st, sh = self.sample_size
        out.append(
            rect(
                (xs["sample"], sy - sh / 2.0),
                st,
                sh,
                style,
                face="accent",
                edge="accent",
                lw=style.lw_hairline,
                zorder=Z_FACE,
            )
        )
        return out

    def local_texts(self, style: Style) -> list[TextSpec]:
        texts = list(self._dimension_drawing(style)[1])
        if self.sample_label:
            xs = self._x_stack()
            sy = float(self.sample_offset)
            top = max(
                self.mount_size[1] / 2.0,
                sy + self.sample_size[1] / 2.0,
                sy + self.carrier_size[1] / 2.0 if self.carrier_size else -math.inf,
            )
            texts.append(
                TextSpec(
                    xy=(xs["mount_face"], top),
                    text=self.sample_label,
                    offset_pt=(0.0, 2.0),
                    size_token="part",
                    color="accent",
                    ha="center",
                    va="bottom",
                )
            )
        return texts

    # -- dimensions -----------------------------------------------------------
    def _check_dimensions(self) -> None:
        names = set(CRYOSTAT_DIMENSIONS)
        for i, entry in enumerate(self.dimensions):
            where = f"cryostat {self.id!r} dimensions[{i}]"
            if isinstance(entry, str):
                entry = {"name": entry}
            if not isinstance(entry, dict):
                raise ValueError(f"{where}: expected a name or a mapping, got {entry!r}")
            unknown = set(entry) - {
                "name",
                "from",
                "to",
                "along",
                "offset",
                "text",
                "value",
                "text_at",
            }
            if unknown:
                raise ValueError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
            if "name" in entry:
                if entry["name"] not in names:
                    import difflib

                    close = difflib.get_close_matches(str(entry["name"]), sorted(names), n=1)
                    hint = f" Did you mean {close[0]!r}?" if close else ""
                    raise ValueError(
                        f"{where}: unknown dimension {entry['name']!r}; known: "
                        f"{', '.join(sorted(names))}.{hint}"
                    )
            elif not ("from" in entry and "to" in entry):
                raise ValueError(f"{where}: give a 'name', or both 'from' and 'to' ports")
            if entry.get("along", "x") not in ALONG:
                raise ValueError(f"{where}: along must be one of {', '.join(ALONG)}")

    def _dimension_specs(self) -> list[dict[str, Any]]:
        """Each requested dimension as ``{from, to, along, offset, text, value}``."""
        ports = self.local_ports()
        specs: list[dict[str, Any]] = []
        auto_index = {"x": 0, "y": 0}
        y_count = 0
        for entry in self.dimensions:
            entry = {"name": entry} if isinstance(entry, str) else dict(entry)
            if "name" in entry:
                start, end, along, default = CRYOSTAT_DIMENSIONS[entry["name"]]
                if start not in ports or end not in ports:
                    continue  # e.g. carrier_thickness with no carrier
            else:
                start, end = entry["from"], entry["to"]
                along, default = entry.get("along", "aligned"), 0.0
                for p in (start, end):
                    if p not in ports:
                        raise ValueError(
                            f"cryostat {self.id!r}: dimension port {p!r} does not exist; "
                            f"available: {', '.join(sorted(ports))}"
                        )
            offset = entry.get("offset")
            if offset is None:
                offset = default or self._auto_offset(along, auto_index)
            p0, p1 = Vec2.of(ports[start]), Vec2.of(ports[end])
            text_at = entry.get("text_at")
            if text_at is None:
                # a vertical callout near the sample is short and sits in the
                # beam: put its value past the end further from the axis
                # beam: put its value past one end, alternating top and bottom
                # so neighbouring callouts do not land on each other
                text_at = "middle"
                if along == "y":
                    upper = "end" if p1.y >= p0.y else "start"
                    lower = "start" if upper == "end" else "end"
                    text_at = upper if y_count % 2 == 0 else lower
                    y_count += 1
            specs.append(
                {
                    "from": p0,
                    "to": p1,
                    "along": along,
                    "offset": float(offset),
                    "text": entry.get("text"),
                    "value": entry.get("value"),
                    "text_at": text_at,
                }
            )
        return specs

    def _auto_offset(self, along: str, index: dict[str, int]) -> float:
        """Stack successive callouts so they do not sit on top of each other.

        Horizontal (``x``) dimensions go below the optical axis, past the sample
        block, in rows 6 mm apart; vertical ones go in front of the sample.
        """
        if along == "x":
            k = index["x"]
            index["x"] += 1
            below = max(self.mount_size[1], self.sample_size[1] + 2 * abs(self.sample_offset)) / 2.0
            return -(below + 5.0 + self.dim_spacing * k)
        if along == "y":
            k = index["y"]
            index["y"] += 1
            return -(6.0 + self.dim_spacing * k)
        k = index["x"]
        index["x"] += 1
        return 6.0 + self.dim_spacing * k

    def _dimension_drawing(self, style: Style) -> tuple[list[Artist], list[TextSpec], list[Vec2]]:
        artists: list[Artist] = []
        texts: list[TextSpec] = []
        points: list[Vec2] = []
        for spec in self._dimension_specs():
            a, t, p = dimension_artists(
                spec["from"],
                spec["to"],
                style,
                offset=spec["offset"],
                along=spec["along"],
                text=spec["text"],
                value=spec["value"],
                fmt=self.dim_fmt,
                frame_angle=self.angle,
                text_at=spec["text_at"],
            )
            artists += a
            texts.append(t)
            points += p
        return artists, texts, points

    def _dimension_points(self) -> list[Vec2]:
        if not self.dimensions:
            return []
        return self._dimension_drawing(Style.publication())[2]

    def dimension_values(self) -> dict[str, float]:
        """The measured value of every *named* dimension this geometry defines, mm."""
        from .dimension import measure

        ports = self.local_ports()
        out: dict[str, float] = {}
        for name, (start, end, along, _) in CRYOSTAT_DIMENSIONS.items():
            if start in ports and end in ports:
                out[name] = measure(Vec2.of(ports[start]), Vec2.of(ports[end]), 0.0, along).value
        return out
