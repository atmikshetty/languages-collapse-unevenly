"""The paper's headline numbers, checked against the released numbers files.

Every value below is quoted in the abstract, introduction or the main results of
"Languages Collapse Unevenly". The numbers files are regenerated from results/ by
`make numbers`; tests/test_reproduce.py checks that regeneration.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NUM = ROOT / "results" / "numbers"


def load(name):
    return json.loads((NUM / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def main():
    return load("numbers_main")


@pytest.fixture(scope="module")
def v2():
    return load("numbers_v2")


@pytest.fixture(scope="module")
def gpu():
    return load("numbers_gpu")


def multiple(main, series, lang):
    """Tail erosion slope per byte, as a multiple of English (A vs fresh-real control R)."""
    t = main["phase1"][series]["tail|bits/byte"][lang]
    return t["multiple_of_en"], t["multiple_of_en_ci95"]


@pytest.mark.parametrize("size,lo,hi", [("0.5B", 2.0, 2.3), ("1.5B", 4.2, 5.7)])
def test_abstract_per_byte_multiples(main, size, lo, hi):
    # "Per byte, Swahili and romanized Hindi erode 2.0--2.3x faster than English at 0.5B
    #  and 4.2--5.7x at 1.5B" (both seeds at each size).
    values = [multiple(main, f"{size}|s{s}", l)[0] for s in (0, 1) for l in ("sw", "hi_latn")]
    assert round(min(values), 1) == lo
    assert round(max(values), 1) == hi
    for s in (0, 1):
        for l in ("sw", "hi_latn"):
            assert multiple(main, f"{size}|s{s}", l)[1][0] > 1  # interval excludes 1


@pytest.mark.parametrize("series", ["0.5B|s0", "0.5B|s1", "1.5B|s0", "1.5B|s1"])
def test_hindi_and_bengali_indistinguishable_from_english(main, series):
    # "In Apertus, Hindi and Bengali are statistically indistinguishable from English per byte."
    for lang in ("hi", "bn"):
        lo, hi = multiple(main, series, lang)[1]
        assert lo < 1 < hi


@pytest.mark.parametrize("gen,sw,hil", [("1", 16.8, 18.6), ("2", 14.3, 13.4)])
def test_qwen_family_replication(gpu, gen, sw, hil):
    # "sw and hi-Latn erode 16.8x and 18.6x English at generation 1 and 14.3x and 13.4x at
    #  generation 2, all intervals above 1" (Addendum E, pooled over two seeds).
    m = gpu["E"]["generations"][gen]["pooled"]["multiple"]
    assert round(m["sw"]["estimate"], 1) == sw
    assert round(m["hi_latn"]["estimate"], 1) == hil
    assert m["sw"]["ci"][0] > 1 and m["hi_latn"]["ci"][0] > 1


def test_qwen_registered_test_supported(gpu):
    assert gpu["E"]["status"] == "supported" and gpu["E"]["all_four_pass"] is True


@pytest.mark.parametrize("lang,est,lo,hi", [("sw", 46.1, 38.1, 55.0), ("hi_latn", 50.2, 41.8, 59.8)])
def test_matched_control_extra_real_gain(gpu, lang, est, lo, hi):
    # "The extra real-text gain is 46.1 [38.1, 55.0] (sw) and 50.2 [41.8, 59.8] (hi-Latn)
    #  milli-bits/byte (paired 97.5% document intervals)" (Addendum D).
    d = gpu["D"]["languages"][lang]
    assert round(1000 * d["difference"]["estimate"], 1) == est
    assert [round(1000 * x, 1) for x in d["difference_ci97_5"]] == [lo, hi]
    assert d["difference_ci97_5"][0] > 0


def test_real_text_helps_more_than_synthetic(main, gpu):
    # "real text helps the weakest varieties 1.5--4.0x as much as synthetic text": 1.5x across the
    # share sweep (sw 2% -> 30%: real-control loss falls 90 vs 61 milli-bits/byte synthetic) and
    # 3.1--4.0x at a 4x budget (Addendum D: sw 4.0x, hi-Latn 3.1x).
    sweep = main["phase2"]["share_gain_2_to_30"]
    assert (round(1000 * sweep["A"]), round(1000 * sweep["R"])) == (61, 90)
    assert round(sweep["R_over_A"], 1) == 1.5
    ratios = {l: gpu["D"]["languages"][l]["gain_ratio"] for l in ("sw", "hi_latn")}
    assert round(ratios["sw"], 1) == 4.0 and round(ratios["hi_latn"], 1) == 3.1
    assert gpu["D"]["status"] == "supported" and gpu["D"]["supported"] is True


@pytest.mark.parametrize("series,value", [("0.5B|s0", -0.00969), ("0.5B|s1", -0.00978)])
def test_h1_registered_contrast(v2, series, value):
    # H1 (swap arm S minus A, registered contrast) in both swap seeds.
    gap = v2["registered"]["H1"][series]["S_minus_A_gap"]
    assert round(gap["estimate"], 5) == value
    assert gap["ci"][1] < 0


def test_gpu_hours_match_paper():
    # App. B: about 44.2 H100-hours through Addendum E and 40.3 A100-hours for Addenda F--K.
    c = json.loads((ROOT / "results/compute/gpu_hours.json").read_text())
    for gpu_name, hours in (("H100 80GB", 44.2), ("A100 80GB", 40.3)):
        assert round(c["totals"][gpu_name], 1) == hours
        rows = [r["gpu_hours"] for r in c["experiments"] if r["gpu"] == gpu_name]
        assert sum(rows) == pytest.approx(c["totals"][gpu_name], abs=0.01)


def test_addendum_f_exposure_intervention():
    # Addendum F (one seed): P-C hi-Latn multiple -1.49 [-1.72, -1.28], a 44% reduction (3.37 -> 1.89);
    # S1-S3 supported; English erosion rose from 31.1 to 39.0 milli-bits/byte; N = 39,621,079 tokens.
    f = load("numbers_exposure")
    assert f["seeds_complete"] == [0] and f["N_tokens"] == 39_621_079
    p = f["primary"]
    assert p["status"] == "supported"
    assert [round(x, 2) for x in (p["difference"]["estimate"], *p["difference"]["ci"])] == [-1.49, -1.72, -1.28]
    assert round(-100 * p["relative_change"]["estimate"]) == 44
    assert round(f["multiples"]["C"]["hi_latn"]["estimate"], 2) == 3.37
    assert round(f["multiples"]["P"]["hi_latn"]["estimate"], 2) == 1.89
    assert [f[k]["status"] for k in ("S1", "S2", "S3")] == ["supported"] * 3
    en = f["erosion_mbpb"]
    assert (round(en["C"]["pooled"]["en"]["estimate"], 1), round(en["P"]["pooled"]["en"]["estimate"], 1)) == (31.1, 39.0)
    # "cut that variety's erosion by 30% ... while Swahili's and Hindi's erosion changed by only +1% and +5%"
    change = {l: round(100 * (en["P"]["pooled"][l]["estimate"] / en["C"]["pooled"][l]["estimate"] - 1))
              for l in ("hi_latn", "sw", "hi")}
    assert change == {"hi_latn": -30, "sw": 1, "hi": 5}


def test_addendum_g_second_qwen_size():
    # Addendum G (Qwen2.5-0.5B, generation 1, three seeds): pooled per-byte multiples of English
    # sw 10.3 [8.4, 12.6], hi-Latn 10.9 [9.2, 12.9], hi 4.6, bn 4.9; all four orderings supported;
    # English 9.2 milli-bits/byte (sw 94.6, hi-Latn 100.3).
    g = load("numbers_qwen05")["G"]
    assert g["status"] == "supported" and g["complete_seeds"] == [0, 1, 2]
    m = g["pooled_multiple_gen1"]
    assert {l: round(m[l]["estimate"], 2) for l in ("hi", "bn", "sw", "hi_latn")} == {
        "hi": 4.57, "bn": 4.90, "sw": 10.28, "hi_latn": 10.90}
    assert [round(x, 1) for x in m["sw"]["ci"]] == [8.4, 12.6]
    assert [round(x, 1) for x in m["hi_latn"]["ci"]] == [9.2, 12.9]
    assert g["ordering"] == {k: "supported" for k in ("sw-hi", "sw-bn", "hi_latn-hi", "hi_latn-bn")}
    assert g["jointly_complete"]["status"] == g["shared_window"]["status"] == "supported"
    e = g["pooled_erosion_mbpb_gen1"]
    assert [round(e[l]["estimate"], 1) for l in ("en", "sw", "hi_latn")] == [9.2, 94.6, 100.3]


def test_mechanism_slope_is_null():
    # "-10.8 milli-bits/byte per 0.1 coverage, CI [-19.2, 2.6]" across 195 transfers in 13 runs.
    m = load("numbers_mechanism")["mechanism"]["primary|X"]
    assert (m["n_obs"], m["n_clusters"]) == (195, 13)
    assert round(m["M1"]["beta_per_0.10"], 1) == -10.8
    assert [round(x, 1) for x in m["M1"]["joint_ci95_per_0.10"]] == [-19.2, 2.6]
    assert m["verdict_prespecified"] == "null"


def test_exposure_tests_pooled_over_two_seeds():
    # Section 7 and Table 4 (Addenda F, H and K; seeds 0-1 pooled): hi-Latn erosion 105.2 -> 73.6
    # milli-bits/byte (-30%), multiple 3.39 -> 1.89 (-1.50 [-1.73, -1.28]); English 31.0 -> 38.9;
    # sw and hi changed little (+2%, +6%); recency contrast 0.17 [0.12, 0.22] (seed 0).
    h = load("numbers_exposure_h")
    p = h["F_pooled_primary"]
    assert p["status"] == "supported" and h["F_pooled_seeds"] == [0, 1]
    assert [round(x, 2) for x in (p["difference"]["estimate"], *p["difference"]["ci"])] == [-1.50, -1.73, -1.28]
    m = h["F_pooled_multiples"]
    assert (round(m["C"]["hi_latn"]["estimate"], 2), round(m["P"]["hi_latn"]["estimate"], 2)) == (3.39, 1.89)
    e = h["F_pooled_erosion_mbpb"]
    assert (round(e["C"]["hi_latn"]["estimate"], 1), round(e["P"]["hi_latn"]["estimate"], 1)) == (105.2, 73.6)
    assert (round(e["C"]["en"]["estimate"], 1), round(e["P"]["en"]["estimate"], 1)) == (31.0, 38.9)
    change = {l: round(100 * (e["P"][l]["estimate"] / e["C"][l]["estimate"] - 1)) for l in ("hi_latn", "sw", "hi", "en")}
    assert change == {"hi_latn": -30, "sw": 2, "hi": 6, "en": 25}
    d = h["primary_D_seed0"]
    assert d["status"] == "supported"
    assert [round(x, 2) for x in (d["D"]["estimate"], *d["D"]["ci"])] == [0.17, 0.12, 0.22]


def test_swahili_pre_exposure_second_seed():
    # Section 7: "Swahili ... fell 29% after its own pre-exposure (two seeds; contrast with hi,
    # registered after seed 0, at seed 1: 0.16 [0.06, 0.25])"; Table 4 P_sw row 2.05 (own vs. C: -29%).
    k2 = load("numbers_seeds_k")["K2"]
    d = k2["primary"]["D_sw"]
    assert [round(x, 2) for x in (d["estimate"], *d["ci"])] == [0.16, 0.06, 0.25]
    pooled = k2["K2_S1_pooled_D_sw"]
    assert round(pooled["pct_change_sw"]["estimate"]) == -29
    assert round(pooled["pct_change_hi"]["estimate"]) == -17
    assert round(k2["seed0_D_sw_seen"]["D_sw"]["estimate"], 2) == 0.17


def test_qwen_three_sizes_and_five_generations():
    # Section 4 / Table 2: generation-1 per-byte multiples of English, pooled over seeds:
    # 0.5B 10.3/10.9, 1.5B 16.8/18.6, 3B 18.6 [13.7, 26.2] / 19.0 [14.5, 25.6] (hi 7.7, bn 10.2);
    # five-generation slope multiples at 0.5B: 5.3 and 5.4.
    k1 = load("numbers_seeds_k")["K1"]
    m = k1["pooled"]["multiple"]
    assert {l: round(m[l]["estimate"], 1) for l in ("hi", "bn", "sw", "hi_latn")} == {
        "hi": 7.7, "bn": 10.2, "sw": 18.6, "hi_latn": 19.0}
    assert [round(x, 1) for x in m["sw"]["ci"]] == [13.7, 26.2]
    assert [round(x, 1) for x in m["hi_latn"]["ci"]] == [14.5, 25.6]
    assert all(m[l]["ci"][0] > 1 for l in ("hi", "bn", "sw", "hi_latn"))
    i = load("numbers_qwen05_long")
    assert i["status"] == "supported"
    s = i["per_byte_slope_multiple"]
    assert (round(s["sw"]["estimate"], 1), round(s["hi_latn"]["estimate"], 1)) == (5.3, 5.4)
