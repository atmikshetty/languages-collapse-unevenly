"""Regenerate every numbers file and figure from results/ into a temporary directory and
check it against the committed copies (CPU only, about a minute).

Skip with:  pytest -m "not reproduce"
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from compare_json import compare  # noqa: E402

# Chains that do not read each other's outputs; the steps inside one chain run in order.
CHAINS = [
    ["analysis/r120m_compare", "analysis/seed1_large_compare", "analysis/analysis_main", "analysis/analysis_v2",
     "analysis/gpu_numbers", "figures/make_figures"],
    ["analysis/analysis_mechanism", "figures/make_figure_mechanism"],
    ["analysis/exposure_endpoints", "analysis/exposure_numbers"],
    ["analysis/qwen05_endpoints", "analysis/qwen05_numbers", "analysis/qwen3b_endpoints", "analysis/qwen3b_numbers",
     "analysis/exposure_h_endpoints", "analysis/exposure_h_numbers", "analysis/seeds_k_endpoints",
     "analysis/seeds_k_numbers"],
    ["analysis/qwen05_long_endpoints", "analysis/qwen05_long_numbers"],
]
OUTPUTS = ["derived/r120m.json", "derived/seed1_large.json", "numbers/numbers_main.json",
           "numbers/numbers_v2.json", "numbers/numbers_gpu.json", "derived/exposure_endpoints.json",
           "numbers/numbers_exposure.json", "numbers/numbers_mechanism.json", "derived/qwen05_endpoints.json",
           "numbers/numbers_qwen05.json", "derived/exposure_endpoints_s01.json", "derived/exposure_h_endpoints.json",
           "numbers/numbers_exposure_h.json", "derived/qwen05_long_endpoints.json", "numbers/numbers_qwen05_long.json",
           "derived/qwen3b_endpoints.json", "numbers/numbers_qwen3b.json", "derived/seeds_k_endpoints.json",
           "numbers/numbers_seeds_k.json"]


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    out = tmp_path_factory.mktemp("regen")
    env = {**os.environ, "COLLAPSE_RESULTS": str(ROOT / "results"), "COLLAPSE_OUT": str(out),
           "COLLAPSE_FIGURES": str(out / "figures"), "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT}",
           "MPLBACKEND": "Agg"}

    def run(chain):
        for script in chain:
            subprocess.run([sys.executable, str(ROOT / f"{script}.py")], cwd=ROOT, env=env, check=True,
                           capture_output=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, CHAINS))  # re-raises the first failure
    return out


@pytest.mark.reproduce
@pytest.mark.parametrize("rel", OUTPUTS)
def test_numbers_regenerate_exactly(regenerated, rel):
    status, differences = compare(regenerated / rel, ROOT / "results" / rel)
    assert status == "identical", differences[:10]


@pytest.mark.reproduce
def test_figures_regenerate_exactly(regenerated):
    committed = sorted((ROOT / "figures").glob("fig_*.p*"))
    assert len(committed) == 18
    assert {p.name for p in committed} == {p.name for p in (regenerated / "figures").glob("fig_*.p*")}
    if "Times New Roman" not in {f.name for f in font_manager.fontManager.ttflist}:
        pytest.skip("the released figures use Times New Roman, which is not installed here")
    for path in committed:
        assert (regenerated / "figures" / path.name).read_bytes() == path.read_bytes(), path.name


def test_numbers_files_are_strict_json():
    for rel in OUTPUTS:
        json.loads((ROOT / "results" / rel).read_text(), parse_constant=lambda c: pytest.fail(f"{rel}: {c}"))
