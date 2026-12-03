"""Check that every drawn beam turn is one the optic could actually produce.

Beams are drawn, not traced: a path is a polyline through the components you
list, so nothing stops a figure showing a 45-degree mirror turning a beam
through 60 degrees.  :func:`check_reflections` walks every beam and applies the
law of reflection at each component the beam turns at::

    d_out = d_in - 2 (d_in . n) n

where ``n`` is the surface normal the component reports through
:meth:`~opticsschematic.components.base.Component.surface_normal`.  It reports

* **reflection** -- the drawn outgoing direction is more than ``tol_deg`` away
  from the one the surface would produce.  The message gives the mirror angle
  that *would* produce the drawn turn, which is usually the fix.
* **back_side** -- the beam strikes a mirror from its uncoated back.  Adding
  180 degrees to the angle keeps the surface and moves the coating.
* **pass_through** -- the beam goes straight through a mirror that is not a
  flip mirror.
* **transmissive_turn** -- the beam bends at a lens, iris, shutter or expander.

A beam that *starts* on a reflecting surface (``"flip:reflect"``,
``"wedge:r1"``, ``"pol1"``) is checked against the direction some other beam
arrives at that component from, so branch arms are covered too.

Components whose ``optical_role`` is ``None`` (sources, detectors, boxes, the
dewar) are never checked; a beam may turn at them freely.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .beam import Beam
from .components.base import Component
from .geometry import Vec2

if TYPE_CHECKING:  # pragma: no cover
    from .bench import Bench

__all__ = ["ReflectionProblem", "check_reflections", "reflect", "angle_between_deg"]

#: below this length (mm) a segment has no meaningful direction
_MIN_SEGMENT = 1e-6
#: a turn smaller than this many degrees counts as "straight through"
_STRAIGHT_DEG = 0.5


@dataclass(frozen=True)
class ReflectionProblem:
    """One beam turn that the optic at that vertex could not produce."""

    beam: str
    component: str
    kind: str
    #: ``reflection``, ``back_side``, ``pass_through`` or ``transmissive_turn``
    problem: str
    #: angular disagreement in degrees (0 where it does not apply)
    error_deg: float
    message: str

    def as_dict(self) -> dict[str, object]:
        return {
            "beam": self.beam,
            "component": self.component,
            "kind": self.kind,
            "problem": self.problem,
            "error_deg": self.error_deg,
            "message": self.message,
        }


# ---------------------------------------------------------------------------
# vector helpers
# ---------------------------------------------------------------------------


def reflect(direction: Vec2, normal: Vec2) -> Vec2:
    """Reflect ``direction`` in a surface with unit ``normal`` (sign irrelevant)."""
    n = normal.unit()
    return direction - n * (2.0 * direction.dot(n))


def angle_between_deg(a: Vec2, b: Vec2) -> float:
    """Unsigned angle between two vectors, degrees in ``[0, 180]``."""
    ua, ub = a.unit(), b.unit()
    c = max(-1.0, min(1.0, ua.dot(ub)))
    return math.degrees(math.acos(c))


def _fold180(angle: float) -> float:
    """Map an angle in degrees to ``(-180, 180]``."""
    a = (angle + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def _angle_for_turn(d_in: Vec2, d_out: Vec2, coated_side: bool) -> float:
    """The component ``angle`` whose surface turns ``d_in`` into ``d_out``.

    The required normal is along ``d_out - d_in``; the local normal is ``-x``,
    so ``angle = atan2(n) - 180``.  For a mirror the normal must face the
    incoming beam (``d_in . n < 0``), which ``d_out - d_in`` always does.
    """
    n = (d_out.unit() - d_in.unit()).unit()
    angle = _fold180(n.angle_deg - 180.0)
    if not coated_side:
        # a two-sided optic: either orientation works, prefer the smaller number
        alt = _fold180(angle + 180.0)
        if abs(alt) < abs(angle):
            angle = alt
    return angle


def _fmt_angle(a: float) -> str:
    return f"{a:g}" if abs(a - round(a)) < 1e-9 else f"{a:.1f}"


# ---------------------------------------------------------------------------
# the check
# ---------------------------------------------------------------------------


@dataclass
class _Vertex:
    beam: str
    index: int
    component: Component
    port: str | None
    point: Vec2


def _vertices(
    beam: Beam, components: Mapping[str, Component]
) -> tuple[list[Vec2], list[_Vertex | None]]:
    """Resolved points of ``beam`` and, for each, the component it sits on (if any)."""
    points: list[Vec2] = []
    owners: list[_Vertex | None] = []
    name = beam.id or "<unnamed>"
    for index, entry in enumerate(beam.path):
        if isinstance(entry, str):
            cid, _, port = entry.partition(":")
            comp = components[cid.strip()]
            port_name = port.strip() or None
            p = comp.port(port_name)
            points.append(p)
            owners.append(_Vertex(name, index, comp, port_name, p))
        else:
            p = Vec2.of(entry)
            points.append(p)
            owners.append(None)
    return points, owners


def _direction(a: Vec2, b: Vec2) -> Vec2 | None:
    d = b - a
    return d if d.norm > _MIN_SEGMENT else None


def _incoming(points: Sequence[Vec2], i: int) -> Vec2 | None:
    """Direction of travel arriving at vertex ``i`` (skips zero-length segments)."""
    for j in range(i - 1, -1, -1):
        d = _direction(points[j], points[i])
        if d is not None:
            return d
    return None


def _outgoing(points: Sequence[Vec2], i: int) -> Vec2 | None:
    for j in range(i + 1, len(points)):
        d = _direction(points[i], points[j])
        if d is not None:
            return d
    return None


def _check_turn(
    beam: str,
    comp: Component,
    port: str | None,
    d_in: Vec2,
    d_out: Vec2,
    tol_deg: float,
    via: str | None = None,
) -> ReflectionProblem | None:
    role = comp.optical_role
    if role is None:
        return None
    turn = angle_between_deg(d_in, d_out)
    where = f"beam {beam!r} at {comp.kind} {comp.id!r}"
    if via:
        where += f" (arriving on beam {via!r})"

    if role == "transmissive":
        if turn > tol_deg:
            return ReflectionProblem(
                beam,
                comp.id,
                comp.kind,
                "transmissive_turn",
                turn,
                f"{where}: the beam turns {turn:.1f} deg at a {comp.kind}, which "
                "transmits -- add a mirror, or route the beam through it straight",
            )
        return None

    normal = comp.surface_normal(port)
    if normal is None:
        return None

    if turn <= _STRAIGHT_DEG:
        # straight through: fine for a splitter or a flipped-out flip mirror
        if role == "mirror" and not getattr(comp, "flip", False):
            return ReflectionProblem(
                beam,
                comp.id,
                comp.kind,
                "pass_through",
                0.0,
                f"{where}: the beam passes straight through a mirror -- "
                "set 'flip: true' if it is a flip mirror, or end the beam here",
            )
        return None

    if role == "mirror" and d_in.dot(normal) > 0.0:
        return ReflectionProblem(
            beam,
            comp.id,
            comp.kind,
            "back_side",
            0.0,
            f"{where}: the beam strikes the uncoated back of the mirror -- "
            f"use angle {_fmt_angle(_fold180(comp.angle + 180.0))} "
            f"(now {_fmt_angle(comp.angle)}) to keep the surface and face the coating "
            "toward the beam",
        )

    expected = reflect(d_in, normal)
    error = angle_between_deg(expected, d_out)
    if error <= tol_deg:
        return None
    need = _angle_for_turn(d_in, d_out, coated_side=(role == "mirror"))
    return ReflectionProblem(
        beam,
        comp.id,
        comp.kind,
        "reflection",
        error,
        f"{where}: angle {_fmt_angle(comp.angle)} reflects the beam toward "
        f"{_fmt_angle(round(expected.angle_deg, 1))} deg but it is drawn going "
        f"{_fmt_angle(round(d_out.angle_deg, 1))} deg ({error:.1f} deg off); "
        f"angle {_fmt_angle(round(need, 1))} would produce the drawn turn",
    )


def check_reflections(
    bench: Bench | None = None,
    tol_deg: float = 1.0,
    *,
    components: Mapping[str, Component] | None = None,
    beams: Sequence[Beam] | None = None,
) -> list[ReflectionProblem]:
    """Every beam turn the optic at that vertex could not physically produce.

    Pass a :class:`~opticsschematic.Bench`, or ``components`` and ``beams``
    directly.  ``tol_deg`` is how far (degrees) a drawn outgoing direction may
    stray from the law of reflection before it is reported; the default of 1
    degree tolerates rounded coordinates but catches a wrong mirror sign.
    """
    if bench is not None:
        bench.resolve_links()
        components = bench.by_id
        beams = bench.beams
    if components is None or beams is None:
        raise TypeError("pass a bench, or both components and beams")

    resolved = [(beam, *_vertices(beam, components)) for beam in beams]
    problems: list[ReflectionProblem] = []

    # every direction a beam arrives at a component from, for branch starts
    arrivals: dict[str, list[tuple[str, Vec2]]] = {}
    for _beam, points, owners in resolved:
        for i, owner in enumerate(owners):
            if owner is None or i == 0:
                continue
            d_in = _incoming(points, i)
            if d_in is not None:
                arrivals.setdefault(owner.component.id, []).append((owner.beam, d_in))

    for beam, points, owners in resolved:
        name = beam.id or "<unnamed>"
        for i, owner in enumerate(owners):
            if owner is None:
                continue
            comp, port = owner.component, owner.port
            d_out = _outgoing(points, i)
            if d_out is None:
                continue  # the beam ends here
            if i > 0:
                d_in = _incoming(points, i)
                if d_in is None:
                    continue
                problem = _check_turn(name, comp, port, d_in, d_out, tol_deg)
                if problem is not None:
                    problems.append(problem)
                continue

            # the beam starts on this component: a branch arm or a continuation
            if comp.optical_role not in ("mirror", "splitter"):
                continue
            if comp.surface_normal(port) is None:
                continue
            feeds = [(b, d) for b, d in arrivals.get(comp.id, []) if b != name]
            if not feeds:
                continue
            # a splitter feeds both arms, so a branch is fine if *any* arriving
            # beam reflects into it; report against the first only if none do
            results = [_check_turn(name, comp, port, d, d_out, tol_deg, via=b) for b, d in feeds]
            if all(r is not None for r in results):
                problems.append(results[0])  # type: ignore[arg-type]

    return problems
