"""Recompute the registered tests and exploratory audits from saved evaluations (CPU).
Run from the repo root:  python analysis/analysis_v2.py  (after analysis/analysis_main.py).
"""

import itertools
import json
from pathlib import Path

import numpy as np

from _paths import AUDIT, HELDOUT, RESULTS, output, upstream
from analysis_main import LANGS, SERIES, load_lineage, rd, spearman
from r120m_compare import EV

B = 1000
SEED = 13
LOG2 = np.log(2)
META = HELDOUT


def draws(mask, lang, *, n=B, stream=0):
    """Row 0 contains each document once. Remaining rows resample within stratum."""
    ix = np.flatnonzero(mask)
    rng = np.random.default_rng([SEED, LANGS.index(lang), stream])
    return np.vstack([ix, rng.choice(ix, size=(n, len(ix)))])


def ratio(num, den, ix):
    return np.asarray(num)[ix].sum(axis=1) / np.asarray(den)[ix].sum(axis=1)


def slope(trajectory):
    g = np.arange(1, len(trajectory) + 1)
    return g @ np.asarray(trajectory) / (g @ g)


def interval(samples, alpha=0.05):
    return {
        "estimate": float(samples[0]),
        "ci": np.quantile(samples[1:], [alpha / 2, 1 - alpha / 2]).tolist(),
    }


def sums(evals, lang, z):
    for ev in evals:
        np.testing.assert_array_equal(ev[lang]["doc_n"], z["n_targets"])
        np.testing.assert_array_equal(ev[lang]["tail"], z["tail"])
    return np.array([ev[lang]["doc_sum"] for ev in evals])


def levels(values, den, ix):
    return np.array([ratio(v, den, ix) for v in values])


def registered(zs):
    h1, h2, h3, pooled = {}, {}, {}, []
    for key, (base, seed) in SERIES.items():
        a, r, G = load_lineage(base, seed)
        if not (base / f"S-s{seed}").exists():
            rows = {}
            for l in LANGS:
                z = zs[l]
                ix = draws(z["tail"], l)
                D = sums(a, l, z) - sums(r, l, z)
                rows[l] = {"A": interval(ratio(slope(D[1:]), z["n_targets"], ix))}
            h1[key] = {
                "languages": rows,
                "ordering_met": all(rows[l]["A"]["ci"][0] > rows["en"]["A"]["ci"][1] for l in ("sw", "hi")),
                "swap_available": False,
            }
        if (base / f"S-s{seed}").exists():
            s, _, _ = load_lineage(base, seed, "S", "swap")
            fits, rows = {}, {}
            for l in LANGS:
                z = zs[l]
                ix = draws(z["tail"], l)
                A, R, S = [levels(sums(ev, l, z), z["n_targets"], ix) for ev in (a, r, s)]
                bA, bS = slope((A - R)[1:]), slope((S - R)[1:])
                delta = S - A
                corrected = slope((delta - delta[0])[1:])
                fits[l] = (bA, bS, corrected)
                rows[l] = {
                    "A": interval(bA),
                    "S": interval(bS),
                    "S_minus_A_g0_to_G": delta[:, 0].tolist(),
                    "S_minus_A_mean_increment_g2_to_G": float((delta[-1, 0] - delta[1, 0]) / (G - 1)),
                    "A_increments_g2_to_G": np.diff((A - R)[1:, 0]).tolist(),
                    "S_increments_g2_to_G": np.diff((S - R)[1:, 0]).tolist(),
                    "S_minus_A_baseline_adjusted_slope": interval(corrected),
                }
            gapA, gapS, adj = [x - y for x, y in zip(fits["sw"], fits["hi"])]
            contrast = gapS - gapA
            h1[key] = {
                "languages": rows,
                "A_gap": interval(gapA),
                "S_gap": interval(gapS),
                "S_minus_A_gap": interval(contrast),
                "adjusted_gap_contrast": interval(adj),
                "constant_offset_multiplier": sum(range(1, G + 1)) / sum(i * i for i in range(1, G + 1)),
                "criterion_met": bool(
                    all(rows[l]["A"]["ci"][0] > rows["en"]["A"]["ci"][1] for l in ("sw", "hi"))
                    and interval(contrast)["ci"][1] < 0
                ),
            }
            pooled.append({**{l: f[0] for l, f in fits.items()}, "gap_contrast": contrast})
        for arm, out in (("B", h2), ("D", h3)):
            if not (base / f"{arm}-s{seed}").exists():
                continue
            target, control, H = load_lineage(base, seed, arm)
            rows, endpoints = {}, {}
            for l in LANGS:
                z = zs[l]
                ix = draws(z["tail"], l)
                T, R = [ratio(sums([ev[-1]], l, z)[0], z["n_targets"], ix) for ev in (target, control)]
                endpoints[l] = T - R
                rows[l] = {"endpoint": interval(T - R)}
                if arm == "B":
                    otherbase, otherseed = SERIES[key[:-1] + "1"]
                    other = rd(otherbase / f"R-s{otherseed}/gen{H}/eval.json")[l]["nll_tail"]
                    band = sorted([0.0, other - R[0]])
                    # Large originally had one seed. Registration specifies the bootstrap CI of R.
                    bootband = np.quantile(R[1:] - R[0], [0.025, 0.975]).tolist()
                    used = band if key.startswith("0.5B") else bootband
                    rows[l].update(
                        R_level=float(R[0]),
                        R_range_centered=band,
                        R_doc_band_centered=bootband,
                        registered_band=used,
                        within_band=bool(used[0] <= T[0] - R[0] <= used[1]),
                        above_band=bool(T[0] - R[0] > used[1]),
                    )
            out[key] = {"G": H, "languages": rows}
            if arm == "D":
                gap = endpoints["hi_latn"] - endpoints["hi"]
                out[key].update(
                    hi_latn_minus_hi=interval(gap),
                    criterion_met=bool(
                        gap[0] > 0 and all(rows[l]["endpoint"]["ci"][0] > 0 for l in ("hi", "hi_latn"))
                    ),
                )
            else:
                out[key]["criterion_met"] = rows["en"]["within_band"] and any(
                    rows[l]["above_band"] for l in LANGS[1:]
                )
    # Same held-out IDs across seeds. Resample complete trajectories and shared documents.
    rng = np.random.default_rng([SEED, 99])
    choices = rng.integers(2, size=(2, B))
    result = {}
    for k in pooled[0]:
        both = np.array([p[k] for p in pooled])
        result[k] = interval(np.r_[both[:, 0].mean(), both[choices, np.arange(1, B + 1)].mean(axis=0)])
    h1["two_seed_mean"] = result
    return {"H1": h1, "H2": h2, "H3": h3}


def trajectories(zs):
    out = {}
    for key, (base, seed) in SERIES.items():
        a, r, G = load_lineage(base, seed)
        rows = {}
        for l in LANGS:
            z = zs[l]
            A, R = [sums(ev, l, z) for ev in (a, r)]
            ix = draws(z["tail"], l)
            units = {}
            for unit, den in (("nats/token", z["n_targets"]), ("bits/byte", z["n_bytes"] * LOG2)):
                av, rv = [levels(v, den, ix)[:, 0] for v in (A, R)]
                units[unit] = {
                    "A": av.tolist(),
                    "R": rv.tolist(),
                    "e": (av - rv).tolist(),
                    "A_absolute_slope": slope((av - av[0])[1:]),
                    "R_absolute_slope": slope((rv - rv[0])[1:]),
                    "adjusted_slope": slope((av - rv)[1:]),
                    "R_max_abs_shift": max(abs(rv - rv[0])),
                }
            den = z["n_bytes"] * LOG2
            sl = slope((A - R)[1:])
            head = draws(~z["tail"], l, stream=1)
            tail_b, head_b = [ratio(sl, den, k) for k in (ix, head)]
            short = z["tail"] & z["ends_with_eos"]
            summaries = {
                name: float(np.mean(sl[mask] / den[mask]))
                for name, mask in (("all_tail", z["tail"]), ("untruncated", short))
            }
            scores = [[ev[l]["belebele"] for ev in arm] for arm in (a, r)]
            acc = {arm: [x["acc"] for x in values] for arm, values in zip(("A", "R"), scores)}
            acc["n_q"] = {arm: [x["n_q"] for x in v] for arm, v in zip(("A", "R"), scores)}
            for g in (1, G):
                acc[f"g{g}_diff_pp"] = 100 * (acc["A"][g] - acc["R"][g])
            rows[l] = {
                "levels": units,
                "tail_head_bpb": {
                    "tail": interval(tail_b),
                    "head": interval(head_b),
                    "interaction": interval(tail_b - head_b),
                    "n_tail": ix.shape[1],
                    "n_head": head.shape[1],
                },
                "doc_unweighted_bpb": {**summaries, "n_untruncated": int(short.sum())},
                "accuracy": acc,
            }
        en = np.array(rows["en"]["levels"]["bits/byte"]["e"])
        for l, row in rows.items():
            e = np.array(row["levels"]["bits/byte"]["e"])
            row["first_later"] = {
                "first": e[1],
                "mean_later": (e[-1] - e[1]) / (G - 1),
                "increments": np.diff(e).tolist(),
                "gap_from_english": (e - en).tolist(),
                "gap_increments": np.diff(e - en).tolist(),
                "first_ratio": e[1] / en[1],
                "later_ratio": (e[-1] - e[1]) / (en[-1] - en[1]),
                "share_of_final_gap": float((e[1] - en[1]) / (e[-1] - en[-1])) if l != "en" else None,
            }
            for k in ("all_tail", "untruncated"):
                row["doc_unweighted_bpb"][k + "_multiple"] = (
                    row["doc_unweighted_bpb"][k] / rows["en"]["doc_unweighted_bpb"][k]
                )
        out[key] = rows
    return out


def eos_check(zs):
    A, R = [rd(EV[k].with_name("eval_positions.json")) for k in ("A30", "R30")]
    out = {}
    for l in LANGS:
        z = zs[l]
        sums([A, R], l, z)
        tail = z["tail"]
        den = LOG2 * z["n_bytes"][tail]
        result = {}
        for label in ("total", "without_eos"):

            def numerator(ev):
                rec = ev[l]
                return np.array(
                    rec["doc_sum"] if label == "total" else rec["position_metrics"]["doc_content_sum"]
                )[tail]

            delta = numerator(A) - numerator(R)
            result[label] = {"pooled": delta.sum() / den.sum(), "doc_mean": np.mean(delta / den)}
        out[l] = result
    for row in out.values():
        for label in row:
            for k in ("pooled", "doc_mean"):
                row[label][k + "_multiple"] = row[label][k] / out["en"][label][k]
    return out


def diversity():
    out = {}
    for key, (base, seed) in SERIES.items():
        dirs = [base / f"gen0-default-s{seed}"] + sorted((base / f"A-s{seed}").glob("gen*"))
        rows = {}
        for d in dirs:
            p = d / "synth_stats.json"
            if p.is_file():
                stats = json.loads(p.read_text(), parse_constant=lambda _: None)
                for v in stats.values():
                    ref = v.get("rare_survival_control")
                    v["rare_coverage_relative"] = v["rare_survival"] / ref if ref else None
                rows["0" if d == dirs[0] else d.name[3:]] = stats
        out[key] = rows
    return out


def exposure(zs):
    previous = rd(upstream("numbers/numbers_main.json"))
    ex = previous["exposure"]
    ref = np.arange(len(ex["fineweb2_words"]))
    perms = np.array([spearman(ref, p) for p in itertools.permutations(ref)])
    coefficients = dict(ex["spearman_log_words"])
    for key, (base, seed) in SERIES.items():
        a, r, _ = load_lineage(base, seed)
        per_word = []
        for l in ex["fineweb2_words"]:
            z = zs[l]
            idx = np.flatnonzero(z["tail"])
            delta = sums(a, l, z) - sums(r, l, z)
            per_word.append(slope(delta[1:, idx].sum(axis=1)) / (LOG2 * z["n_words"][idx].sum()))
        coefficients[key + "|tail|bits/word"] = spearman(list(ex["fineweb2_words"].values()), per_word)
    stats = {}
    for k, rho in coefficients.items():
        stats[k] = {
            "rho": rho,
            "p_negative_reference": float(np.mean(perms <= rho + 1e-10)),
            "p_two_sided": float(np.mean(abs(perms) >= abs(rho) - 1e-10)),
        }
    return {
        "varieties": list(ex["fineweb2_words"]),
        "words": ex["fineweb2_words"],
        "n_permutations": len(perms),
        "rank_statistics": stats,
        "seed_multiples": {
            k: {l: v["tail|bits/byte"][l]["multiple_of_en"] for l in LANGS[1:]}
            for k, v in previous["phase1"].items()
        },
    }


def accumulation(zs):
    out = {}
    for key, (base, seed) in SERIES.items():
        if not (base / f"B-s{seed}").exists():
            continue
        b, r, G = load_lineage(base, seed, "B")
        a, _, _ = load_lineage(base, seed)
        rows = {}
        for l in LANGS:
            z = zs[l]
            idx = np.flatnonzero(z["tail"])
            A, Bb, R = [
                sums(ev[: G + 1], l, z)[:, idx].sum(axis=1) / (LOG2 * z["n_bytes"][idx].sum())
                for ev in (a, b, r)
            ]
            ba, bb = slope((A - R)[1:]), slope((Bb - R)[1:])
            rows[l] = {"A": ba, "B": bb, "absolute_reduction": ba - bb, "fraction": 1 - bb / ba}
        out[key] = {"G": G, "bpb_per_generation": rows}
    return out


def budget(zs, matched_r30=None):
    files = {k: EV[k] for k in ("A30b4", "A120", "R30", "R120")}
    if matched_r30:
        files["R30"] = matched_r30
    evs = {k: rd(p) for k, p in files.items()}
    cells = {}
    for k, p in files.items():
        train = rd(p.with_name("train.json"))
        cells[k] = {
            "source": str(Path("results") / p.relative_to(RESULTS)) if p.is_relative_to(RESULTS) else p.name,
            "nominal": train["tokens_per_gen"],
            "optimizer_config": train["train_cfg"],
            "packed_train_tokens": train["train"]["train_tokens"],
            "updates": train["train"]["steps"],
            "loss_tokens_before_packing": sum(r["loss_tokens"] for r in train["mix_counts"].values()),
        }
    results = {}
    for l in LANGS:
        z = zs[l]
        ix = draws(z["tail"], l, n=2000)
        lev = {k: ratio(sums([ev], l, z)[0], z["n_bytes"] * LOG2, ix) for k, ev in evs.items()}
        real, syn = lev["R30"] - lev["R120"], lev["A30b4"] - lev["A120"]
        results[l] = {
            "levels_bpb": {k: v[0] for k, v in lev.items()},
            "A_minus_R_bpb": {
                "30M": interval(lev["A30b4"] - lev["R30"]),
                "120M": interval(lev["A120"] - lev["R120"]),
            },
            "real_gain": interval(real),
            "synthetic_gain": interval(syn),
            "difference": interval(real - syn),
            "difference_ci97_5": interval(real - syn, 0.025)["ci"],
            "gain_ratio": float(real[0] / syn[0]) if interval(syn)["ci"][0] > 0 else None,
        }
    doubled_lr = rd(upstream("numbers/numbers_main.json"))["phase2"]["interventions"]["2x LR"]
    return {
        "cells": cells,
        "languages": results,
        "n_boot": 2000,
        "optimizer": {
            "source": "src/collapse/train.py:train",
            "name": "AdamW",
            "betas": [0.9, 0.95],
            "eps": 1e-8,
            "schedule": "linear warmup then cosine",
        },
        "native_to_double_lr_erosion_change_pct": {l: doubled_lr[l]["change_vs_native_pct"] for l in LANGS},
    }


def main():
    zs = {l: dict(np.load(META / f"{l}.npz")) for l in LANGS}
    out = {
        "bootstrap": {
            "seed": SEED,
            "draws": B,
            "unit": "document within variety and stratum; paired across arms, generations and shared seeds; percentile intervals",
        },
        "registered": registered(zs),
        "trajectories": trajectories(zs),
        "eos_phase2": eos_check(zs),
        "accuracy_chance": 1 / 4,
        "heldout_windows": {
            "qwen2.5-1.5b": rd(AUDIT / "acl/qwen_heldout_audit.json"),
            "apertus": {
                l: {
                    "documents": len(z["tail"]),
                    "tail_documents": int(z["tail"].sum()),
                    "truncated_fraction": float((~z["ends_with_eos"]).mean()),
                    "tail_truncated_fraction": float((~z["ends_with_eos"][z["tail"]]).mean()),
                    "bytes_per_target": float(z["n_bytes"].sum() / z["n_targets"].sum()),
                }
                for l, z in zs.items()
            },
        },
        "diversity": diversity(),
        "exposure": exposure(zs),
        "accumulation": accumulation(zs),
        "budget": budget(zs),
        "share_sweep": rd(upstream("numbers/numbers_main.json"))["phase2"]["share_sweep_mbits_per_byte"],
    }
    output("numbers/numbers_v2.json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
