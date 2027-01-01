import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_exported_configs_match_config_py():
    subprocess.run([sys.executable, str(ROOT / "tools/export_configs.py"), "--check"], check=True)


def test_every_reported_run_has_a_config_and_results():
    sys.path.insert(0, str(ROOT / "src"))
    from collapse import config as C

    released = {p.name for p in (ROOT / "results/runs").iterdir() if p.is_dir()}
    defined = {C.PHASES[p].run_name for p in C.PHASES}
    assert released <= defined, released - defined
