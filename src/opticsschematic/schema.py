"""YAML loading and validation.

Validation is strict and reports *every* problem it finds in one pass, each
with the line number and the offending id::

    tpa_bench.yml:47: component 'm3': unknown kind 'mirrror'
    tpa_bench.yml:98: beam 'main' path[6]: unknown component id 'flipp'

Nothing is silently skipped.  A bench description that does not describe a
bench is an error, not a figure with a missing part.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .beam import LINE_STYLES, Beam
from .bench import Bench
from .components.base import Component, component_kinds, get_component_class
from .geometry import COMPASS
from .style import Style

__all__ = [
    "BenchValidationError",
    "SchemaIssue",
    "build_bench",
    "load_bench",
    "load_yaml",
]

#: keys accepted under ``meta:``
META_KEYS = frozenset(
    {"title", "description", "author", "style", "grid", "grid_pitch", "width_mm", "notes"}
)
#: keys accepted for a ``beams:`` entry
BEAM_KEYS = frozenset(
    {"id", "path", "color", "style", "width", "label", "taper", "alpha", "zorder"}
)
TOP_LEVEL_KEYS = frozenset({"meta", "components", "beams"})


# ---------------------------------------------------------------------------
# line-number tracking
# ---------------------------------------------------------------------------


class _TrackedDict(dict):
    """A mapping that remembers which YAML line it started on."""

    line: int = 0


class _TrackedList(list):
    line: int = 0


class _Loader(yaml.SafeLoader):
    """SafeLoader that records source lines on every mapping and sequence."""


def _construct_mapping(loader: _Loader, node: yaml.Node) -> _TrackedDict:
    loader.flatten_mapping(node)
    data = _TrackedDict(loader.construct_pairs(node, deep=True))
    data.line = node.start_mark.line + 1
    return data


def _construct_sequence(loader: _Loader, node: yaml.Node) -> _TrackedList:
    data = _TrackedList(loader.construct_sequence(node, deep=True))
    data.line = node.start_mark.line + 1
    return data


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)
_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_SEQUENCE_TAG, _construct_sequence)


def _line_of(obj: Any, default: int | None = None) -> int | None:
    return getattr(obj, "line", default)


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SchemaIssue:
    """One validation failure, located in the source file."""

    message: str
    line: int | None = None
    source: str | None = None

    def __str__(self) -> str:
        where = self.source or "<bench>"
        return f"{where}:{self.line}: {self.message}" if self.line else f"{where}: {self.message}"


class BenchValidationError(ValueError):
    """Raised when a bench description does not validate.

    Carries every issue found, not just the first.
    """

    def __init__(self, issues: Sequence[SchemaIssue], source: str | None = None) -> None:
        self.issues = list(issues)
        self.source = source
        head = (
            f"{len(self.issues)} problem{'s' if len(self.issues) != 1 else ''} "
            f"in {source or 'the bench description'}:"
        )
        super().__init__("\n".join([head, *(f"  {issue}" for issue in self.issues)]))


@dataclass
class _Collector:
    source: str | None = None
    issues: list[SchemaIssue] = field(default_factory=list)

    def add(self, message: str, line: int | None = None) -> None:
        self.issues.append(SchemaIssue(message, line, self.source))

    def raise_if_any(self) -> None:
        if self.issues:
            raise BenchValidationError(self.issues, self.source)


def _suggest(name: str, options: Iterable[str]) -> str:
    close = difflib.get_close_matches(str(name), list(options), n=3, cutoff=0.5)
    return f"  Did you mean {', '.join(repr(c) for c in close)}?" if close else ""


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def load_yaml(path: str | Path) -> Any:
    """Parse a YAML file, keeping source lines on mappings and sequences."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchValidationError(
            [SchemaIssue(f"cannot read bench file: {exc.strerror or exc}")], str(p)
        ) from None
    try:
        return yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        line = mark.line + 1 if mark is not None else None
        problem = getattr(exc, "problem", None) or str(exc)
        raise BenchValidationError(
            [SchemaIssue(f"YAML syntax error: {problem}", line, str(p))], str(p)
        ) from None


def load_bench(path: str | Path) -> Bench:
    """Load and validate a bench description from a YAML file."""
    p = Path(path)
    return build_bench(load_yaml(p), source=str(p))


# ---------------------------------------------------------------------------
# validation and construction
# ---------------------------------------------------------------------------


def build_bench(data: Any, source: str | None = None) -> Bench:
    """Validate a parsed bench description and build a :class:`Bench`."""
    errors = _Collector(source)

    if data is None:
        errors.add("the bench description is empty")
        errors.raise_if_any()
    if not isinstance(data, Mapping):
        errors.add(f"the bench description must be a mapping, got {type(data).__name__}")
        errors.raise_if_any()

    unknown = sorted(set(data) - TOP_LEVEL_KEYS)
    for key in unknown:
        errors.add(
            f"unknown top-level key {key!r}; expected {', '.join(sorted(TOP_LEVEL_KEYS))}"
            f"{_suggest(key, TOP_LEVEL_KEYS)}",
            _line_of(data),
        )

    meta, style = _build_meta(data.get("meta"), errors)
    components = _build_components(data.get("components"), errors)
    beams = _build_beams(data.get("beams"), components, errors)
    errors.raise_if_any()

    bench = Bench(
        components=list(components.values()),
        beams=beams,
        style=style,
        meta=meta,
        source=source,
    )
    _validate_links(bench, errors)
    errors.raise_if_any()
    return bench


def _build_meta(raw: Any, errors: _Collector) -> tuple[dict[str, Any], Style]:
    if raw is None:
        return {}, Style.publication()
    line = _line_of(raw)
    if not isinstance(raw, Mapping):
        errors.add(f"'meta' must be a mapping, got {type(raw).__name__}", line)
        return {}, Style.publication()

    meta = dict(raw)
    for key in sorted(set(meta) - META_KEYS):
        errors.add(
            f"meta: unknown key {key!r}; expected {', '.join(sorted(META_KEYS))}"
            f"{_suggest(key, META_KEYS)}",
            line,
        )

    try:
        style = Style.from_dict(meta.get("style"))
    except ValueError as exc:
        errors.add(f"meta.style: {exc}", line)
        style = Style.publication()

    # 'grid' takes a bool, or a pitch in mm as a convenient shorthand
    grid = meta.get("grid")
    if isinstance(grid, bool):
        style.grid = grid
    elif isinstance(grid, (int, float)):
        style.grid = True
        style.grid_pitch = float(grid)
    elif grid is not None:
        errors.add(
            f"meta.grid must be true/false or a pitch in mm, got {grid!r}",
            line,
        )
    if "grid_pitch" in meta:
        pitch = meta["grid_pitch"]
        if isinstance(pitch, (int, float)) and pitch > 0:
            style.grid_pitch = float(pitch)
        else:
            errors.add(f"meta.grid_pitch must be a positive number, got {pitch!r}", line)
    return meta, style


def _allowed_component_keys(cls: type[Component]) -> set[str]:
    return set(cls.field_names()) | {"kind"} | set(cls.EXTRA_KEYS)


def _build_components(raw: Any, errors: _Collector) -> dict[str, Component]:
    built: dict[str, Component] = {}
    if raw is None:
        return built
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        errors.add(f"'components' must be a list, got {type(raw).__name__}", _line_of(raw))
        return built

    seen_lines: dict[str, int | None] = {}
    for index, spec in enumerate(raw):
        line = _line_of(spec, _line_of(raw))
        if not isinstance(spec, Mapping):
            errors.add(f"components[{index}] must be a mapping, got {type(spec).__name__}", line)
            continue

        cid = spec.get("id")
        where = f"component {cid!r}" if cid else f"components[{index}]"
        if not cid:
            errors.add(f"components[{index}]: missing required field 'id'", line)
        elif not isinstance(cid, str):
            errors.add(f"components[{index}]: 'id' must be a string, got {cid!r}", line)
            cid = None
        elif cid in seen_lines:
            errors.add(
                f"duplicate component id {cid!r} (first defined at line {seen_lines[cid]})",
                line,
            )
            continue

        kind = spec.get("kind")
        if not kind:
            errors.add(f"{where}: missing required field 'kind'", line)
            continue
        try:
            cls = get_component_class(kind)
        except KeyError:
            errors.add(
                f"{where}: unknown kind {kind!r}; known kinds are "
                f"{', '.join(component_kinds())}{_suggest(kind, component_kinds())}",
                line,
            )
            continue

        allowed = _allowed_component_keys(cls)
        for key in sorted(set(spec) - allowed):
            errors.add(
                f"{where} ({kind}): unknown key {key!r}; accepted keys are "
                f"{', '.join(sorted(allowed - {'kind'}))}{_suggest(key, allowed)}",
                line,
            )

        if cls.requires_pos and "pos" not in spec:
            errors.add(f"{where} ({kind}): missing required field 'pos'", line)
            continue
        if "pos" in spec and not _is_point(spec["pos"]):
            errors.add(f"{where} ({kind}): 'pos' must be [x, y] in mm, got {spec['pos']!r}", line)
            continue
        if "label_pos" in spec and not _is_label_pos(spec["label_pos"]):
            errors.add(
                f"{where} ({kind}): 'label_pos' must be 'auto', a compass point "
                f"({', '.join(sorted(COMPASS))}) or [dx, dy] in mm, "
                f"got {spec['label_pos']!r}",
                line,
            )
            continue

        payload = {k: v for k, v in spec.items() if k != "kind"}
        try:
            component = cls.from_spec(payload)
        except (ValueError, TypeError) as exc:
            # component constructors already name themselves; don't say it twice
            detail = str(exc)
            prefix = "" if cid and repr(cid) in detail else f"{where} ({kind}): "
            errors.add(f"{prefix}{detail}", line)
            continue

        if cid:
            seen_lines[cid] = line
            built[cid] = component
            component.source_line = line
    return built


def _build_beams(raw: Any, components: Mapping[str, Component], errors: _Collector) -> list[Beam]:
    beams: list[Beam] = []
    if raw is None:
        return beams
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        errors.add(f"'beams' must be a list, got {type(raw).__name__}", _line_of(raw))
        return beams

    seen: dict[str, int | None] = {}
    for index, spec in enumerate(raw):
        line = _line_of(spec, _line_of(raw))
        if not isinstance(spec, Mapping):
            errors.add(f"beams[{index}] must be a mapping, got {type(spec).__name__}", line)
            continue

        bid = spec.get("id")
        where = f"beam {bid!r}" if bid else f"beams[{index}]"
        if bid is not None and not isinstance(bid, str):
            errors.add(f"beams[{index}]: 'id' must be a string, got {bid!r}", line)
            continue
        if bid in seen and bid is not None:
            errors.add(f"duplicate beam id {bid!r} (first defined at line {seen[bid]})", line)
            continue

        for key in sorted(set(spec) - BEAM_KEYS):
            errors.add(
                f"{where}: unknown key {key!r}; accepted keys are "
                f"{', '.join(sorted(BEAM_KEYS))}{_suggest(key, BEAM_KEYS)}",
                line,
            )

        path = spec.get("path")
        if path is None:
            errors.add(f"{where}: missing required field 'path'", line)
            continue
        if not isinstance(path, Sequence) or isinstance(path, (str, bytes)):
            errors.add(f"{where}: 'path' must be a list, got {type(path).__name__}", line)
            continue
        if len(path) < 2:
            errors.add(f"{where}: 'path' needs at least two points, got {len(path)}", line)
            continue

        if not _check_path(path, where, components, errors, line):
            continue

        style_name = spec.get("style", "solid")
        if style_name not in LINE_STYLES:
            errors.add(
                f"{where}: unknown line style {style_name!r}; expected "
                f"{', '.join(sorted(LINE_STYLES))}",
                line,
            )
            continue
        taper = spec.get("taper")
        if taper is not None and not _is_point(taper):
            errors.add(f"{where}: 'taper' must be [start_mm, end_mm], got {taper!r}", line)
            continue

        payload = {k: v for k, v in spec.items() if k in BEAM_KEYS}
        payload["path"] = [_normalise_path_entry(e) for e in path]
        try:
            beams.append(Beam(**payload))
        except (ValueError, TypeError) as exc:
            errors.add(f"{where}: {exc}", line)
            continue
        if bid is not None:
            seen[bid] = line
    return beams


def _check_path(
    path: Sequence[Any],
    where: str,
    components: Mapping[str, Component],
    errors: _Collector,
    line: int | None,
) -> bool:
    ok = True
    for i, entry in enumerate(path):
        if isinstance(entry, str):
            cid, _, port = entry.partition(":")
            cid, port = cid.strip(), port.strip()
            comp = components.get(cid)
            if comp is None:
                errors.add(
                    f"{where} path[{i}]: unknown component id {cid!r}{_suggest(cid, components)}",
                    line,
                )
                ok = False
                continue
            if port:
                ports = comp.local_ports()
                if port not in ports:
                    errors.add(
                        f"{where} path[{i}]: component {cid!r} ({comp.kind}) has no port "
                        f"{port!r}; available ports: {', '.join(sorted(ports))}"
                        f"{_suggest(port, ports)}",
                        line,
                    )
                    ok = False
        elif _is_point(entry):
            continue
        else:
            errors.add(
                f"{where} path[{i}]: expected a component id, an 'id:port' reference or "
                f"an [x, y] waypoint, got {entry!r}",
                line,
            )
            ok = False
    return ok


def _validate_links(bench: Bench, errors: _Collector) -> None:
    """Check ``carries`` / ``connect`` / ``targets`` cross-references."""
    comps = bench.by_id
    for comp in bench.components:
        try:
            comp.resolve_links(comps)
        except KeyError as exc:
            message = exc.args[0] if exc.args else str(exc)
            errors.add(str(message), comp.source_line)


# ---------------------------------------------------------------------------
# small predicates
# ---------------------------------------------------------------------------


def _is_point(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    )


def _is_label_pos(value: Any) -> bool:
    if _is_point(value):
        return True
    return isinstance(value, str) and (
        value.strip().lower() == "auto" or value.strip().upper() in COMPASS
    )


def _normalise_path_entry(entry: Any) -> Any:
    return tuple(float(v) for v in entry) if _is_point(entry) else entry
