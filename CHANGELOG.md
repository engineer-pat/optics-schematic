# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to semantic versioning.

## [Unreleased]

### Added

- **Mirror-angle checking.** `opticsschematic check` (and
  `Bench.check_reflections()`) applies the law of reflection at every mirror
  and splitter a beam turns at, flags beams that hit a mirror's back, pass
  straight through a fixed mirror, or bend at a lens, and names the angle that
  would produce the drawn turn. Impossible turns fail `check`; tune with
  `--reflect-tol`, skip with `--no-reflections`. Components opt in through
  `optical_role` and `REFLECT_PORTS`.
- **`cryostat` component**: an optical cryostat in section -- vacuum shroud
  (round or rectangular) with a flat entrance window, radiation shield with
  aperture and optional cold window, cold finger, hatched sample block, chip
  carrier and sample. Every feature is a port, and named `dimensions`
  (`window_to_sample`, `shield_to_sample`, `sample_height`, `sample_offset`,
  ...) are measured from the geometry; custom ones go between any two ports.
- **`dimension` component**: a mechanical-drawing dimension line between any
  two components, ports or points, aligned or along x / y, with measured or
  supplied text. Tracks the components it names.
- `examples/cryostat_mount.yml`, and the cryostat in the gallery.

### Fixed

- `examples/tpa_bench.yml`: the wedge beamsplitter was drawn mirror-imaged
  (angle -65 reflects up, away from both pick-off detectors); now 70. The
  main beam passes the wedge at `wedge:in`, removing a 2.4 degree kink.

## [0.1.0] - 2026-08-26

First release.

### Added

- **Bench description in YAML** with strict validation: every problem is
  reported in one pass with its line number and the offending id, including
  unknown kinds, unknown keys, missing required fields, duplicate ids,
  dangling beam references, unknown ports, and bad `carries` / `connect` /
  `targets` cross-references. Nothing is skipped silently.
- **20 component kinds**: mirror (with flipper mount), lens (six profiles),
  polarizer, waveplate, iris, nd_filter, window, beamsplitter, wedge_plate,
  beam_expander, shutter, box, umbilical, camera, energy_meter, beam_stop,
  sample, stage, dewar, annotation.
- **Transform-based placement.** Components draw in local coordinates and are
  placed with an `Affine2D`; ports and extents use the same transform, so a
  component correct at 0 degrees is correct at any angle. Text stays
  horizontal unless a component opts into rotation.
- **Beam routing** through component ids, `"id:port"` references and explicit
  waypoints, with dashed conditional branches, a weaker weight for pick-offs,
  and `taper` for beams whose diameter changes.
- **Measured label placement**: blocks are drawn, measured from the renderer,
  then moved. `auto` scores all eight sides against components, other labels
  and every beam segment, tries progressively larger standoffs, grows leader
  lines when pushed out, and warns by component id when it cannot find space.
- **Parts-table export** in beam-path order as rows, Markdown, LaTeX booktabs
  or a pandas DataFrame, generated from the same object the figure is drawn
  from so the two cannot drift apart.
- **Print correctness**: figures created at true physical width (`single` 88,
  `onehalf` 120, `double` 180 mm), TrueType font embedding for PDF/PS, and
  editable SVG text with an opt-in `text_as_paths`.
- **Three style presets** — `publication`, `slide` and `draft` (breadboard
  grid, component ids, coordinate readout, collisions ringed) — with per-token
  overrides from YAML.
- **CLI**: `render`, `check`, `table` and `kinds`.
- `examples/tpa_bench.yml`, `examples/minimal.yml` and
  `examples/render_examples.py`.
