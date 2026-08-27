"""One optional baseline-image comparison.

Pixel comparison is deliberately *not* the primary test: it breaks on a
matplotlib point release or a font substitution, which says nothing about
whether the library is correct.  This single baseline catches wholesale
rendering regressions and is marked so CI can skip it:

    pytest --mpl                      # compare against the baseline
    pytest -m "not mpl_image_compare" # skip it entirely
    pytest --mpl-generate-path=tests/baseline tests/test_baseline.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest  # noqa: E402

from opticsschematic import Bench  # noqa: E402

MINIMAL = Path(__file__).resolve().parents[1] / "examples" / "minimal.yml"


@pytest.mark.mpl_image_compare(baseline_dir="baseline", filename="minimal.png", tolerance=12)
def test_minimal_example_looks_right():
    fig, _ = Bench.from_yaml(MINIMAL).render(width_mm="single")
    return fig
