"""Geometry primitives: 2-D vectors, affine helpers and polyline routing.

All coordinates in this package are optical-table coordinates in **millimetres**,
origin bottom-left, ``x`` to the right and ``y`` up.  Angles are degrees,
counter-clockwise positive.

The rule that keeps the rest of the package simple: components are built in
*local* coordinates centred on their own origin and unrotated, and are placed
with an affine transform.  Nothing in this package hand-computes rotated
vertices.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Union

import numpy as np
from matplotlib.transforms import Affine2D

__all__ = [
    "COMPASS",
    "BBox",
    "PointLike",
    "Vec2",
    "as_vec",
    "compass_offset",
    "global_to_local",
    "local_to_global",
    "mpl_transform",
    "nearest_point_on_bbox",
    "polyline",
    "polyline_length",
    "segment_hits_bbox",
    "rotation_matrix",
    "taper_polygon",
    "vertex_normals",
]

PointLike = Union["Vec2", tuple[float, float], Sequence[float], np.ndarray]


@dataclass(frozen=True)
class Vec2:
    """An immutable 2-D point/vector in millimetres."""

    x: float
    y: float

    # -- construction ----------------------------------------------------
    @classmethod
    def of(cls, value: PointLike) -> Vec2:
        if isinstance(value, Vec2):
            return value
        seq = tuple(float(v) for v in value)  # type: ignore[arg-type]
        if len(seq) != 2:
            raise ValueError(f"expected a 2-element point, got {value!r}")
        return cls(seq[0], seq[1])

    # -- arithmetic ------------------------------------------------------
    def __add__(self, other: PointLike) -> Vec2:
        o = Vec2.of(other)
        return Vec2(self.x + o.x, self.y + o.y)

    def __sub__(self, other: PointLike) -> Vec2:
        o = Vec2.of(other)
        return Vec2(self.x - o.x, self.y - o.y)

    def __mul__(self, k: float) -> Vec2:
        return Vec2(self.x * k, self.y * k)

    __rmul__ = __mul__

    def __truediv__(self, k: float) -> Vec2:
        return Vec2(self.x / k, self.y / k)

    def __neg__(self) -> Vec2:
        return Vec2(-self.x, -self.y)

    def __iter__(self):
        yield self.x
        yield self.y

    def __len__(self) -> int:
        return 2

    def __getitem__(self, i: int) -> float:
        return (self.x, self.y)[i]

    # -- vector maths ----------------------------------------------------
    def dot(self, other: PointLike) -> float:
        o = Vec2.of(other)
        return self.x * o.x + self.y * o.y

    @property
    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def unit(self) -> Vec2:
        n = self.norm
        if n == 0.0:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / n, self.y / n)

    def perp(self) -> Vec2:
        """The vector rotated +90 degrees (left normal)."""
        return Vec2(-self.y, self.x)

    def rotated(self, angle_deg: float) -> Vec2:
        c, s = _cos_sin(angle_deg)
        return Vec2(c * self.x - s * self.y, s * self.x + c * self.y)

    @property
    def angle_deg(self) -> float:
        return math.degrees(math.atan2(self.y, self.x))

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


def as_vec(value: PointLike) -> Vec2:
    """Alias for :meth:`Vec2.of` that reads better at call sites."""
    return Vec2.of(value)


def _cos_sin(angle_deg: float) -> tuple[float, float]:
    r = math.radians(angle_deg)
    return math.cos(r), math.sin(r)


# ---------------------------------------------------------------------------
# affine helpers
# ---------------------------------------------------------------------------


def rotation_matrix(angle_deg: float) -> np.ndarray:
    """2x2 counter-clockwise rotation matrix."""
    c, s = _cos_sin(angle_deg)
    return np.array([[c, -s], [s, c]], dtype=float)


def _as_array(points: Iterable[PointLike]) -> np.ndarray:
    pts = [tuple(Vec2.of(p)) for p in points]
    if not pts:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(pts, dtype=float)


def local_to_global(
    points: Iterable[PointLike], pos: PointLike, angle_deg: float = 0.0
) -> np.ndarray:
    """Map local component coordinates to table coordinates.

    Equivalent to ``Affine2D().rotate_deg(angle_deg).translate(*pos)``.
    """
    pts = _as_array(points)
    if pts.size == 0:
        return pts
    origin = np.asarray(tuple(Vec2.of(pos)), dtype=float)
    return pts @ rotation_matrix(angle_deg).T + origin


def global_to_local(
    points: Iterable[PointLike], pos: PointLike, angle_deg: float = 0.0
) -> np.ndarray:
    """Inverse of :func:`local_to_global`."""
    pts = _as_array(points)
    if pts.size == 0:
        return pts
    origin = np.asarray(tuple(Vec2.of(pos)), dtype=float)
    return (pts - origin) @ rotation_matrix(angle_deg)


def mpl_transform(pos: PointLike, angle_deg: float = 0.0) -> Affine2D:
    """The matplotlib transform placing a local-coordinate artist on the table.

    Add ``ax.transData`` to it before assigning it to an artist.
    """
    p = Vec2.of(pos)
    return Affine2D().rotate_deg(angle_deg).translate(p.x, p.y)


# ---------------------------------------------------------------------------
# bounding boxes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BBox:
    """An axis-aligned bounding box in table coordinates."""

    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        x0, x1 = sorted((float(self.x0), float(self.x1)))
        y0, y1 = sorted((float(self.y0), float(self.y1)))
        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y0", y0)
        object.__setattr__(self, "y1", y1)

    @classmethod
    def from_points(cls, points: Iterable[PointLike]) -> BBox:
        pts = _as_array(points)
        if pts.size == 0:
            raise ValueError("cannot build a bbox from zero points")
        return cls(
            float(pts[:, 0].min()),
            float(pts[:, 1].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].max()),
        )

    @classmethod
    def union_all(cls, boxes: Iterable[BBox]) -> BBox | None:
        boxes = [b for b in boxes if b is not None]
        if not boxes:
            return None
        out = boxes[0]
        for b in boxes[1:]:
            out = out.union(b)
        return out

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def center(self) -> Vec2:
        return Vec2((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)

    @property
    def corners(self) -> np.ndarray:
        return np.array(
            [[self.x0, self.y0], [self.x1, self.y0], [self.x1, self.y1], [self.x0, self.y1]],
            dtype=float,
        )

    def union(self, other: BBox) -> BBox:
        return BBox(
            min(self.x0, other.x0),
            min(self.y0, other.y0),
            max(self.x1, other.x1),
            max(self.y1, other.y1),
        )

    def expanded(self, dx: float, dy: float | None = None) -> BBox:
        dy = dx if dy is None else dy
        return BBox(self.x0 - dx, self.y0 - dy, self.x1 + dx, self.y1 + dy)

    def contains(self, point: PointLike) -> bool:
        p = Vec2.of(point)
        return self.x0 <= p.x <= self.x1 and self.y0 <= p.y <= self.y1

    def intersects(self, other: BBox, pad: float = 0.0) -> bool:
        return not (
            self.x1 + pad < other.x0
            or other.x1 + pad < self.x0
            or self.y1 + pad < other.y0
            or other.y1 + pad < self.y0
        )

    def overlap_area(self, other: BBox) -> float:
        w = min(self.x1, other.x1) - max(self.x0, other.x0)
        h = min(self.y1, other.y1) - max(self.y0, other.y0)
        return w * h if (w > 0 and h > 0) else 0.0

    def gap_to(self, other: BBox) -> float:
        """Shortest distance between two boxes (0 if they touch or overlap)."""
        dx = max(self.x0 - other.x1, other.x0 - self.x1, 0.0)
        dy = max(self.y0 - other.y1, other.y0 - self.y1, 0.0)
        return math.hypot(dx, dy)

    def support(self, direction: PointLike) -> float:
        """Half-width of the box along ``direction`` (its support function)."""
        d = Vec2.of(direction)
        return abs(d.x) * self.width / 2.0 + abs(d.y) * self.height / 2.0

    def translated(self, dx: float, dy: float) -> BBox:
        return BBox(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy)

    def distance_to(self, point: PointLike) -> float:
        """Shortest distance from ``point`` to this box (0 if inside)."""
        p = Vec2.of(point)
        dx = max(self.x0 - p.x, 0.0, p.x - self.x1)
        dy = max(self.y0 - p.y, 0.0, p.y - self.y1)
        return math.hypot(dx, dy)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


def nearest_point_on_bbox(box: BBox, target: PointLike) -> Vec2:
    """The point of ``box`` closest to ``target`` (clamped into the box)."""
    t = Vec2.of(target)
    return Vec2(min(max(t.x, box.x0), box.x1), min(max(t.y, box.y0), box.y1))


# ---------------------------------------------------------------------------
# compass placement
# ---------------------------------------------------------------------------

_D = math.sqrt(0.5)

#: Unit direction for each compass point, y up.
COMPASS: dict[str, tuple[float, float]] = {
    "N": (0.0, 1.0),
    "NE": (_D, _D),
    "E": (1.0, 0.0),
    "SE": (_D, -_D),
    "S": (0.0, -1.0),
    "SW": (-_D, -_D),
    "W": (-1.0, 0.0),
    "NW": (-_D, _D),
    "C": (0.0, 0.0),
}


def compass_offset(point: str, distance: float) -> Vec2:
    """Offset vector ``distance`` mm away from a component, in a compass direction."""
    key = str(point).strip().upper()
    if key not in COMPASS:
        raise ValueError(
            f"unknown compass point {point!r}; expected one of {', '.join(sorted(COMPASS))}"
        )
    dx, dy = COMPASS[key]
    return Vec2(dx * distance, dy * distance)


# ---------------------------------------------------------------------------
# polyline routing
# ---------------------------------------------------------------------------


def polyline(points: Iterable[PointLike], drop_duplicates: bool = True) -> np.ndarray:
    """Normalise an iterable of points into an ``(n, 2)`` float array."""
    arr = _as_array(points)
    if drop_duplicates and len(arr) > 1:
        keep = [0]
        for i in range(1, len(arr)):
            if not np.allclose(arr[i], arr[keep[-1]], atol=1e-9):
                keep.append(i)
        arr = arr[keep]
    return arr


def polyline_length(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _cumulative_length(points: np.ndarray) -> np.ndarray:
    if len(points) < 2:
        return np.zeros(len(points))
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def vertex_normals(points: np.ndarray) -> np.ndarray:
    """Unit left-normals at each vertex, averaged across adjacent segments."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n < 2:
        return np.zeros((n, 2), dtype=float)
    seg = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(seg, axis=1, keepdims=True)
    seg_len[seg_len == 0.0] = 1.0
    tang = seg / seg_len
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    out = np.empty((n, 2), dtype=float)
    out[0] = nrm[0]
    out[-1] = nrm[-1]
    for i in range(1, n - 1):
        v = nrm[i - 1] + nrm[i]
        ln = float(np.linalg.norm(v))
        out[i] = nrm[i] if ln < 1e-9 else v / ln
    return out


def taper_polygon(points: np.ndarray, width_start: float, width_end: float) -> np.ndarray:
    """A closed polygon following ``points`` whose width ramps along the path.

    Used to draw a beam whose diameter changes -- for example downstream of a
    beam expander, where the widening carries real information.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2:
        raise ValueError("a tapered beam needs at least two points")
    s = _cumulative_length(pts)
    total = s[-1] if s[-1] > 0 else 1.0
    half = 0.5 * (width_start + (width_end - width_start) * (s / total))
    nrm = vertex_normals(pts)
    left = pts + nrm * half[:, None]
    right = pts - nrm * half[:, None]
    return np.vstack([left, right[::-1]])


def segment_hits_bbox(p0: PointLike, p1: PointLike, box: BBox) -> bool:
    """Whether the segment ``p0``-``p1`` touches ``box`` (slab method)."""
    a, b = Vec2.of(p0), Vec2.of(p1)
    if box.contains(a) or box.contains(b):
        return True
    t0, t1 = 0.0, 1.0
    for lo, hi, start, delta in (
        (box.x0, box.x1, a.x, b.x - a.x),
        (box.y0, box.y1, a.y, b.y - a.y),
    ):
        if abs(delta) < 1e-12:
            if start < lo or start > hi:
                return False
            continue
        near, far = (lo - start) / delta, (hi - start) / delta
        if near > far:
            near, far = far, near
        t0, t1 = max(t0, near), min(t1, far)
        if t0 > t1:
            return False
    return True
