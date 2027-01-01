"""Registered Addendum H analysis on fake trees built from F's released seed-0 cells."""

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results/runs"
sys.path.insert(0, str(ROOT / "analysis"))
F_CELLS = [RUNS / f"acl-exposure-{c}-v1/apertus-0.5b/{d}" for c in "pc"
           for d in ("gen0-default-s0", "P2_A-s0/gen1", "P2_R-s0/gen1")]
pytestmark = pytest.mark.skipif(not all((d / "eval.json").exists() for d in F_CELLS),
                                reason="F's released cells not present")
NAMES = ("eval.json", "done.json", "synth_stats.json")


def _copy(src_phase, dst_phase, dst_root, seed=0):
    """Copy F's seed-0 cell of ``src_phase`` as ``dst_phase`` seed ``seed``, relabelling the records."""
    from collapse import config as C

    s_lang, d_lang = C.EXPOSURE_ALL_PHASES[src_phase], C.EXPOSURE_ALL_PHASES[dst_phase]
    src = RUNS / src_phase / "apertus-0.5b"
    dst = dst_root / dst_phase / "apertus-0.5b"
    for s_rel, d_rel in ((f"pre-{s_lang}-s0", f"pre-{d_lang}-s{seed}"), ("gen0-default-s0", f"gen0-default-s{seed}"),
                         ("P2_A-s0/gen1", f"P2_A-s{seed}/gen1"), ("P2_R-s0/gen1", f"P2_R-s{seed}/gen1")):
        (dst / d_rel).mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            if not (src / s_rel / name).exists():
                continue
            if name != "done.json":
                shutil.copy(src / s_rel / name, dst / d_rel / name)
                continue
            rec = json.loads((src / s_rel / name).read_text())
            rec.update(phase=dst_phase, seed=seed)
            if "lang" in rec:
                rec.update(lang=d_lang, order_seed=100 * seed + 50)
            if "init" in rec:
                rec["init"] = f"/vol/runs/{dst_phase}/apertus-0.5b/pre-{d_lang}-s{seed}/ckpt"
            (dst / d_rel / name).write_text(json.dumps(rec))


def test_recency_null_gives_supported_and_identity_gives_unmet(tmp_path):
    import exposure_h_endpoints as E

    a = tmp_path / "a"  # P_hi copies C: hi unchanged while hi-Latn fell -> D = 0 - ln(73.6/105.1) > 0
    _copy("acl-exposure-p-v1", "acl-exposure-p-v1", a)
    _copy("acl-exposure-c-v1", "acl-exposure-c-v1", a)
    _copy("acl-exposure-c-v1", "acl-exposure-phi-v1", a)
    out = E.main(a)
    assert out["primary"]["status"] == "supported"
    assert out["primary"]["D"]["estimate"] == pytest.approx(-out["primary"]["R_P_hiL_hi_latn"]["estimate"])
    assert out["H_S1_abs_hi"]["difference_mbpb"]["estimate"] == 0
    assert out["H_S1_abs_hi"]["label"] == "no detectable change"
    assert out["H_R_replication_seed1"]["status"] == "incomplete"
    assert out["exploratory_P_sw"]["status"] == "not run"

    b = tmp_path / "b"  # every condition copies C: D = 0 -> unmet
    for ph in ("acl-exposure-p-v1", "acl-exposure-c-v1", "acl-exposure-phi-v1"):
        _copy("acl-exposure-c-v1", ph, b)
    assert E.main(b)["primary"]["status"] == "unmet"


def test_seed1_replication_and_pooled_d(tmp_path):
    import exposure_h_endpoints as E

    for s in (0, 1):  # seed 1 duplicates seed 0 (P_hiL real P, C real C, P_hi copies P)
        _copy("acl-exposure-p-v1", "acl-exposure-p-v1", tmp_path, s)
        _copy("acl-exposure-c-v1", "acl-exposure-c-v1", tmp_path, s)
        _copy("acl-exposure-p-v1", "acl-exposure-phi-v1", tmp_path, s)
    out = E.main(tmp_path)
    r = out["H_R_replication_seed1"]
    assert r["primary_seed1"]["status"] == "replicated" and r["S1_seed1"]["status"] == "supported"
    assert out["H_S2_D_seed1_pooled"]["pooled"]["D"]["estimate"] == pytest.approx(out["primary"]["D"]["estimate"])
    assert out["F_registered_script"]["seeds_complete"] == [0, 1]
    assert out["C_seed0_vs_seed1"]["hi"]["s1_minus_s0_mbpb"]["estimate"] == 0


def test_mismatched_mix_raises(tmp_path):
    import exposure_h_endpoints as E

    _copy("acl-exposure-p-v1", "acl-exposure-p-v1", tmp_path)
    _copy("acl-exposure-c-v1", "acl-exposure-c-v1", tmp_path)
    _copy("acl-exposure-c-v1", "acl-exposure-phi-v1", tmp_path)
    p = tmp_path / "acl-exposure-phi-v1/apertus-0.5b/P2_R-s0/gen1/done.json"
    rec = json.loads(p.read_text())
    rec["mix_counts"] = {"other": 1}
    p.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="token-matched"):
        E.main(tmp_path)


def test_release_copy_is_h_as_reported(tmp_path):
    """H's cells with P_sw at seed 0 give H as reported; Addendum K later added P_sw seed 1 to the same run directory."""
    import exposure_h_endpoints as E

    copy = E.h_cells(RUNS, tmp_path)
    assert not list((copy / "acl-exposure-psw-v1").rglob("*-s1")) and list((copy / "acl-exposure-c-v1").rglob("*-s1"))
    reported = json.loads(json.dumps(E.main(copy)))
    released = json.loads((ROOT / "results/derived/exposure_h_endpoints.json").read_text())
    assert reported == released and "P_sw-s1" not in released["complete_cells"]
