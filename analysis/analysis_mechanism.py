"""Exploratory (post hoc) mechanism and equivalence re-analyses from saved local results. CPU only.

Run from the repo root:  python analysis/analysis_mechanism.py
Writes results/numbers/numbers_mechanism.json. Deterministic (fixed seeds, sorted inputs).

Reads only: results/runs/**/eval.json and synth_stats.json, results/heldout/<lang>.npz.
Everything here is post hoc; nothing below was in the Phase 1 pre-registration.

=====================================================================================================
PRE-SPECIFICATION (written and committed before this script was first run on the outcome data)
=====================================================================================================
Before writing this block the author of this script had seen: the paper text (gen-0 rare-coverage
values per variety, share-sweep erosion levels), and one synth_stats.json (sw02 seed 0). No
transfer-level regression of erosion on coverage had been computed.

Analysis 1: teacher-tail mechanism test across transfers.
  Unit of observation: one transfer (lineage, step g -> g+1, variety).
  X  (primary)   = teacher relative rare-type coverage = rare_survival / rare_survival_control from the
                   synth_stats.json of the teacher that produced the student's training data.
  X' (secondary) = N-adjusted thinning, -log kappa, kappa = log(1 - c_T) / log(1 - c_R) (single-rate
                   Poisson sampling model, Analysis 3). Relative coverage depends mechanically on the
                   sample size N, which the share sweep changes 15x for sw; X' removes that dependence
                   under the model.
  Y              = increment in held-out tail erosion, milli-bits per UTF-8 byte:
                   Y = e(g+1) - e(g), e(g) = [sum_tail L_A(g) - sum_tail L_R(g)] / (ln2 * sum_tail bytes).
                   e(0) = 0 for every lineage whose arm A starts from the shared gen-0 model; for arm S,
                   e(0) is the swapped-vs-default gen-0 offset. Only with a shared start does first-step Y equal e(1).
  Primary sample (Apertus, arm-A-type transfers with a same-recipe real control):
     Phase 1 arm A: 0.5B s0, s1; 1.5B s0, s1; g = 0..4.
     Phase 1 arm S (share swap): 0.5B s0, s1; g = 0..4 (teacher at g = 0 is gen0-swap).
     Phase 2 native gen 1: seeds 0, 1, 2.
     Phase 2 share sweep gen 1: sw 2/5/10/30% seed 0; sw 2/30% seed 1.
  Excluded a priori: arm D (only English is synthetic, so non-English students do not see a teacher's
     samples); arm B (students see a mixture of real gen-0 data and several teachers); chained A
     (different initialisation); Phase 2 optimizer interventions b1eta2 / b4eta2-fixed30m (identical
     samples to native s0, so X is copied while Y differs only by optimizer); 120M cells (budget and
     update-count confound, no same-recipe gen-0 teacher stats for R120).
  Sensitivity samples: (i) primary + Phase 2 cap fix and second sampler (qg0) gen-1 cells, which reuse
     the native s0 gen-0 model with different samplers and are scored against native P2_R-s0;
     (ii) primary + Qwen2.5-1.5B (two seeds, g = 0, 1), with Qwen-specific fixed effects.
  Models (OLS):
     M1 (primary)  Y ~ beta*X + FE[variety x model] + FE[transfer cell = lineage x step].
                   Two-way fixed effects: beta uses only within-variety variation, net of anything
                   common to all varieties in a transfer (generation, recipe, seed, run).
     M1s (strict)  as M1 but FE[variety x model x (first step vs later step)].
     M0 / M0x      Y ~ FE[non-English variety x model] + FE[transfer cell] (+ beta*X). The change in the
                   sw and hi_latn coefficients when X is added is the share of the between-variety gap
                   "explained" by X. This uses between-variety variation and is correlational (n = 5
                   varieties).
  Dependence: transfers in one lineage share a teacher chain, a real control and (in Phase 1) the
     seed's held-out losses, so clusters = independent runs: Phase 1 (size, seed) [arms A and S of a
     seed share R], each Phase 2 seed of native, each share-sweep run. 13 Apertus clusters (+2 Qwen).
     All runs are scored on the same 1000 held-out documents per variety, so held-out sampling noise
     is shared across runs and cluster resampling alone misses it.
  Inference: (a) joint bootstrap, B = 2000: resample clusters with replacement AND tail documents
     within variety (same document draw applied to every run), percentile 95% CI; (b) wild cluster
     restricted bootstrap-t (Webb six-point weights, 9999 draws) for H0: beta = 0, CR1 standard errors.
  Reported: beta per 0.10 of relative coverage (mbits/byte), CI, two-sided wild p, within (partial) R^2,
     attenuation of the sw and hi_latn variety coefficients.
  Expected sign under the exposure / thin-tail account: beta < 0 (lower teacher coverage -> larger
     erosion increment). Decision rule, stated now: "supports" only if the M1 joint CI excludes 0 with
     beta < 0 and M1s has the same sign; "null" if the CI includes 0; "contradicts" if CI excludes 0 with
     beta > 0.
  Share-sweep lever: within the 9 share-sweep/native gen-1 runs (sw share 2, 5, 10, 10, 10, 10, 30, 2,
     30%), regress Y_sw - mean(Y_hi, Y_bn, Y_hil) on X_sw - mean(X_hi, X_bn, X_hil) (fixed-share
     varieties as run-level controls) and report raw Y_sw vs X_sw; bootstrap over runs and documents.

Analysis 2: TOST equivalence, Apertus per-byte five-generation tail slope multiple of English.
  Replicates the paper's interval exactly (analysis_main.py:phase1, tail, bits/byte: 1000 document
  bootstraps, rng seed 20261117 + 97 * variety index, independent draws per variety). TOST at
  alpha = 0.05 <=> the 90% percentile interval lies inside [1 - d, 1 + d], d in {0.15, 0.25, 0.5}.
  Also: log-symmetric margins [1/(1+d), 1+d], and a two-seed mean multiple per size (the paper's
  draws reuse the same document indices across seeds, so averaging the two seeds is paired).

Analysis 3: minimal sampling model.
  A type with per-word probability p appears in an N-word sample with probability 1 - exp(-N p).
  Approximate all rare types by one rate: c_R = 1 - exp(-N p), c_T = 1 - exp(-N kappa p) for the
  teacher, so kappa = log(1 - c_T) / log(1 - c_R) is the teacher's effective rate multiplier on rare
  types, independent of N. Check 1: kappa_sw should be roughly constant across the share sweep although
  N changes ~15x (relative coverage need not be). Check 2: does -log kappa per variety order the gen-1
  per-byte erosion (Spearman over 5 varieties, per lineage)?
=====================================================================================================

POST-RUN CORRECTIONS (added after the first run, commit 061824b; the pre-specification above is unchanged)
  1. Decision-rule sign. The rule above was written for X, where the account predicts beta < 0. X' is
     -log kappa (larger = thinner), where it predicts beta > 0. The first run applied the X rule to X'
     and mislabelled a positive X' slope "contradicts"; the verdict now uses the predicted sign per
     predictor. No estimate changed.
  2. M0/M0x. With transfer-cell fixed effects, FE[variety x model] and FE[non-English variety x model]
     span the same column space, so M0x is algebraically M1 and its beta is the within-variety beta,
     not a between-variety one. The "attenuation" is therefore beta_within x (between-variety mean
     difference in X) / raw gap: an extrapolation of the within slope, not separate evidence. M0x's
     duplicate beta is no longer reported; attenuation is kept with that caveat.
  3. Post-run diagnostics (not pre-specified, reported to locate the M1 signal): M1 with X on
     Phase 1 only, Phase 2 only, first steps only (g = 0) and later steps only (g >= 1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import HELDOUT, RUNS, output  # noqa: E402

VOL = RUNS
META = HELDOUT
LANGS = ("en", "hi", "bn", "sw", "hi_latn")
LOG2 = np.log(2)
B_JOINT = 2000
B_WILD = 9999
SEED = 20261224


def rd(p):
    return json.loads(Path(p).read_text(), parse_constant=lambda _: float("nan"))


# --------------------------------------------------------------------------------------------------
# Lineages
# --------------------------------------------------------------------------------------------------
def lineages():
    """Each lineage: list of steps (teacher synth_stats dir, student eval A(g+1), control R(g+1),
    A(g), R(g)) with a cluster id and model label."""
    out = []
    s5, l5 = VOL / "main-small/apertus-0.5b", VOL / "large/apertus-1.5b"
    p1 = [("0.5B", s5, 0), ("0.5B", s5, 1), ("1.5B", l5, 0), ("1.5B", VOL / "p2seed-large-v1/apertus-1.5b", 1)]
    for model, base, s in p1:
        for arm, g0 in (("A", "default"), ("S", "swap")):
            if not (base / f"{arm}-s{s}").exists():
                continue
            steps = []
            for g in range(5):
                teacher = base / (f"gen0-{g0}-s{s}" if g == 0 else f"{arm}-s{s}/gen{g}")
                a_prev = base / (f"gen0-{g0}-s{s}" if g == 0 else f"{arm}-s{s}/gen{g}")
                r_prev = base / (f"gen0-default-s{s}" if g == 0 else f"R-s{s}/gen{g}")
                steps.append(dict(g=g, teacher=teacher, a=base / f"{arm}-s{s}/gen{g + 1}",
                                  r=base / f"R-s{s}/gen{g + 1}", a_prev=a_prev, r_prev=r_prev))
            out.append(dict(name=f"P1-{model}-{arm}-s{s}", model=model, cluster=f"P1-{model}-s{s}",
                            family="apertus", set="primary", share_sw=0.15 if arm == "S" else 0.10, steps=steps))

    def gen1(name, run, a, r, s, share, cluster, set_="primary", teacher_run=None):
        base = VOL / run / "apertus-0.5b"
        tbase = VOL / (teacher_run or run) / "apertus-0.5b"
        g0 = base / f"gen0-default-s{s}"
        rbase = VOL / ("p2gate-native-v1" if r is None else run) / "apertus-0.5b"
        return dict(name=name, model="0.5B", cluster=cluster, family="apertus", set=set_, share_sw=share,
                    steps=[dict(g=0, teacher=tbase / f"gen0-default-s{s}", a=base / f"{a}-s{s}/gen1",
                                r=rbase / f"{r or 'P2_R'}-s{s}/gen1", a_prev=g0, r_prev=g0)])

    out.append(gen1("P2-native-s0", "p2gate-native-v1", "P2_A", "P2_R", 0, 0.10, "P2-native-s0"))
    for s in (1, 2):
        out.append(gen1(f"P2-native-s{s}", "p2seed-native-v1", "P2_A", "P2_R", s, 0.10, f"P2-native-s{s}"))
    for pct in ("02", "05", "10", "30"):
        out.append(gen1(f"P2-sw{pct}-s0", f"p2share-sw{pct}-v1", f"P2_SW{pct}_A", f"P2_SW{pct}_R", 0,
                        int(pct) / 100, f"P2-sw{pct}-s0"))
    for pct in ("02", "30"):
        out.append(gen1(f"P2-sw{pct}-s1", f"p2seed-sw{pct}-v1", f"P2_SW{pct}_A", f"P2_SW{pct}_R", 1,
                        int(pct) / 100, f"P2-sw{pct}-s1"))
    # Sensitivity (i): same gen-0 model as native s0, different sampler; scored against native P2_R-s0.
    out.append(gen1("P2-capfix-s0", "p2gate-capfix-v1", "P2_CAP", None, 0, 0.10, "P2-native-s0", "capqg0"))
    out.append(gen1("P2-qg0-s0", "p2gate-qg0-v1", "P2_QG0", None, 0, 0.10, "P2-native-s0", "capqg0"))
    # Sensitivity (ii): Qwen.
    qb = VOL / "acl-qwen-v1/qwen2.5-1.5b"
    for s in (0, 1):
        steps = []
        for g in range(2):
            teacher = qb / (f"gen0-default-s{s}" if g == 0 else f"A-s{s}/gen{g}")
            steps.append(dict(g=g, teacher=teacher, a=qb / f"A-s{s}/gen{g + 1}", r=qb / f"R-s{s}/gen{g + 1}",
                              a_prev=teacher if g == 0 else qb / f"A-s{s}/gen{g}",
                              r_prev=teacher if g == 0 else qb / f"R-s{s}/gen{g}"))
        out.append(dict(name=f"Qwen-s{s}", model="Qwen", cluster=f"Qwen-s{s}", family="qwen", set="qwen",
                        share_sw=0.10, steps=steps))
    return out


def kappa(c_t, c_r):
    return float(np.log1p(-c_t) / np.log1p(-c_r))


# --------------------------------------------------------------------------------------------------
# Build transfer table with per-document numerators for the document bootstrap
# --------------------------------------------------------------------------------------------------
def build(zs):
    cache = {}

    def ev(p):
        p = Path(p) / "eval.json"
        if p not in cache:
            cache[p] = rd(p)
        return cache[p]

    rows = []
    for lin in lineages():
        for st in lin["steps"]:
            stats = rd(Path(st["teacher"]) / "synth_stats.json")
            evs = {k: ev(st[k]) for k in ("a", "r", "a_prev", "r_prev")}
            for l in LANGS:
                z = zs[l]
                tail = np.flatnonzero(z["tail"])
                if lin["family"] == "apertus":
                    for e in evs.values():
                        np.testing.assert_array_equal(e[l]["doc_n"], z["n_targets"])
                        np.testing.assert_array_equal(np.asarray(e[l]["tail"], bool), z["tail"])
                    nbytes = np.asarray(z["n_bytes"], float)
                else:
                    hu = evs["a"][l]["heldout_units"]
                    for e in evs.values():
                        np.testing.assert_array_equal(e[l]["heldout_units"]["n_bytes"], hu["n_bytes"])
                        np.testing.assert_array_equal(np.asarray(e[l]["tail"], bool), z["tail"])
                    nbytes = np.asarray(hu["n_bytes"], float)
                d = {k: np.asarray(e[l]["doc_sum"], float) for k, e in evs.items()}
                num = (d["a"] - d["r"]) - (d["a_prev"] - d["r_prev"])  # nats per document
                level1 = d["a"] - d["r"]
                c_t, c_r = stats[l]["rare_survival"], stats[l]["rare_survival_control"]
                rows.append(dict(
                    lineage=lin["name"], cluster=lin["cluster"], model=lin["model"], family=lin["family"],
                    set=lin["set"], g=st["g"], variety=l, share_sw=lin["share_sw"],
                    cell=f"{lin['name']}|g{st['g']}", n_words_teacher=stats[l]["n_words"],
                    X=c_t / c_r, Xk=-np.log(kappa(c_t, c_r)), c_t=c_t, c_r=c_r,
                    num=num[tail], lev_num=level1[tail], den=nbytes[tail] * LOG2,
                ))
    for r in rows:
        r["Y"] = 1000 * r["num"].sum() / r["den"].sum()
        r["E_next"] = 1000 * r["lev_num"].sum() / r["den"].sum()
    return rows


# --------------------------------------------------------------------------------------------------
# Regression helpers
# --------------------------------------------------------------------------------------------------
def design(rows, fe_keys, xkey=None):
    cols = {}
    for i, r in enumerate(rows):
        for fk in fe_keys:
            lab = fk(r)
            if lab is None:
                continue
            cols.setdefault(lab, np.zeros(len(rows)))[i] = 1.0
    F = np.column_stack([cols[k] for k in sorted(cols)]) if cols else np.zeros((len(rows), 0))
    labels = sorted(cols)
    x = None if xkey is None else np.array([r[xkey] for r in rows], float)
    return F, labels, x


def residualize(F, v):
    if F.shape[1] == 0:
        return v - v.mean()
    coef, *_ = np.linalg.lstsq(F, v, rcond=None)
    return v - F @ coef


def fwl(F, x, y):
    xt, yt = residualize(F, x), residualize(F, y)
    beta = float(xt @ yt / (xt @ xt))
    return beta, xt, yt


def cr1_t(F, x, y, clusters, beta0=0.0):
    beta, xt, yt = fwl(F, x, y)
    e = yt - beta * xt
    G = len(set(clusters))
    n = len(y)
    k = np.linalg.matrix_rank(np.column_stack([F, x])) if F.shape[1] else 1
    meat = sum((xt[clusters == c] @ e[clusters == c]) ** 2 for c in np.unique(clusters))
    se = np.sqrt(meat) / (xt @ xt) * np.sqrt(G / (G - 1) * (n - 1) / (n - k))
    return beta, float(se), float((beta - beta0) / se)


FE_VM = lambda r: f"v:{r['variety']}|{r['model']}"  # noqa: E731
FE_VMS = lambda r: f"v:{r['variety']}|{r['model']}|{'first' if r['g'] == 0 else 'later'}"  # noqa: E731
FE_CELL = lambda r: f"c:{r['cell']}"  # noqa: E731
FE_NONEN = lambda r: None if r["variety"] == "en" else f"d:{r['variety']}|{r['model']}"  # noqa: E731

MODELS = {"M1": [FE_VM, FE_CELL], "M1s": [FE_VMS, FE_CELL]}


def fit_attenuation(rows, xkey, yvals):
    F0, lab0, _ = design(rows, [FE_NONEN, FE_CELL])
    Fx = np.column_stack([F0, np.array([r[xkey] for r in rows], float)])
    c0, *_ = np.linalg.lstsq(F0, yvals, rcond=None)
    cx, *_ = np.linalg.lstsq(Fx, yvals, rcond=None)
    out = {}
    for model in sorted({r["model"] for r in rows}):
        for v in ("sw", "hi_latn", "hi", "bn"):
            key = f"d:{v}|{model}"
            if key in lab0:
                j = lab0.index(key)
                out[f"{v}|{model}"] = {"without_X": float(c0[j]), "with_X": float(cx[j]),
                                       "attenuation": float(1 - cx[j] / c0[j]) if c0[j] != 0 else None}
    return out, float(cx[-1])


PREDICTED_SIGN = {"X": -1, "Xk": +1, "c_t": -1}


def regress_set(rows, xkey, rng, docdraws, models=None):
    """Point estimates + joint (cluster x document) bootstrap + wild cluster bootstrap."""
    y = np.array([r["Y"] for r in rows])
    clusters = np.array([r["cluster"] for r in rows])
    uc = sorted(set(clusters))
    res = {"n_obs": len(rows), "n_clusters": len(uc), "n_cells": len({r["cell"] for r in rows}),
           "clusters": uc, "x": xkey}
    # Point estimates
    models = models or MODELS
    for mname, fes in models.items():
        F, _, x = design(rows, fes, xkey)
        beta, se, t = cr1_t(F, x, y, clusters)
        _, xt, yt = fwl(F, x, y)
        res[mname] = {"beta": beta, "beta_per_0.10": beta * 0.10, "cr1_se": se, "cr1_t": t,
                      "within_R2": float(np.corrcoef(xt, yt)[0, 1] ** 2),
                      "sd_within_X": float(xt.std()), "sd_within_Y": float(yt.std())}
        # Wild cluster restricted bootstrap-t (H0: beta = 0), Webb weights. Vectorised: under FWL,
        # residualised y* = M (yr + w*er) = w*er because M yr = 0 and er = M y is already residualised.
        er = residualize(F, y)
        webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
        cidx = np.array([uc.index(c) for c in clusters])
        W = webb[rng.integers(6, size=(B_WILD, len(uc)))]
        M = np.eye(len(y)) - F @ np.linalg.pinv(F) if F.shape[1] else np.eye(len(y)) - 1 / len(y)
        yst = (W[:, cidx] * er) @ M.T  # (B, n) residualised bootstrap outcomes
        sxx = xt @ xt
        bst = yst @ xt / sxx
        est = yst - bst[:, None] * xt
        k = np.linalg.matrix_rank(np.column_stack([F, x]))
        n, Gc = len(y), len(uc)
        meat = np.zeros(B_WILD)
        for c in range(Gc):
            m = cidx == c
            meat += (est[:, m] @ xt[m]) ** 2
        sest = np.sqrt(meat) / sxx * np.sqrt(Gc / (Gc - 1) * (n - 1) / (n - k))
        tstar = bst / sest
        res[mname]["wild_p_two_sided"] = float(np.mean(np.abs(tstar) >= abs(t)))
    att, _ = fit_attenuation(rows, xkey, y)
    res["attenuation"] = att
    res["attenuation_note"] = ("beta_within x between-variety mean X difference / raw gap (M0x == M1 under "
                               "cell FE); an extrapolation of the within slope, not separate evidence")
    # Joint bootstrap
    boots = {m: [] for m in models}
    att_boot = {k: [] for k in att}
    by_cluster = {c: [i for i, r in enumerate(rows) if r["cluster"] == c] for c in uc}
    cl_draws = rng.integers(len(uc), size=(B_JOINT, len(uc)))
    for b in range(B_JOINT):
        sel, relabel = [], []
        for copy, ci in enumerate(cl_draws[b]):
            for i in by_cluster[uc[ci]]:
                sel.append(i)
                relabel.append(copy)
        sub = []
        for i, copy in zip(sel, relabel):
            r = dict(rows[i])
            ix = docdraws[r["variety"]][b]
            r["Y"] = 1000 * r["num"][ix].sum() / r["den"][ix].sum()
            r["cell"] = f"{r['cell']}#{copy}"
            r["cluster"] = f"{r['cluster']}#{copy}"
            sub.append(r)
        yb = np.array([r["Y"] for r in sub])
        for mname, fes in models.items():
            F, _, x = design(sub, fes, xkey)
            if np.allclose(residualize(F, x), 0):
                boots[mname].append(np.nan)
                continue
            boots[mname].append(fwl(F, x, yb)[0])
        if "M1" not in models:
            continue
        a, _ = fit_attenuation(sub, xkey, yb)
        for k in att_boot:
            att_boot[k].append(a.get(k, {}).get("attenuation", np.nan))
    for m, v in boots.items():
        v = np.array(v)
        ok = v[np.isfinite(v)]
        target = res[m]
        target["joint_ci95"] = np.quantile(ok, [0.025, 0.975]).tolist()
        target["joint_ci95_per_0.10"] = (0.10 * np.quantile(ok, [0.025, 0.975])).tolist()
        target["joint_frac_negative"] = float(np.mean(ok < 0))
        target["joint_frac_predicted_sign"] = float(np.mean(np.sign(ok) == PREDICTED_SIGN[xkey]))
        target["n_valid_draws"] = int(ok.size)
    for k, v in att_boot.items():
        v = np.array(v, float)
        v = v[np.isfinite(v)]
        res["attenuation"][k]["joint_ci95"] = np.quantile(v, [0.025, 0.975]).tolist() if v.size else None
    if "M1s" not in models:
        return res
    sgn = PREDICTED_SIGN[xkey]
    lo, hi = sorted(sgn * np.array(res["M1"]["joint_ci95"]))
    if lo > 0 and sgn * res["M1s"]["beta"] > 0:
        verdict = "supports"
    elif hi < 0:
        verdict = "contradicts"
    else:
        verdict = "null"
    res["predicted_sign"] = sgn
    res["verdict_prespecified"] = verdict
    return res


def sweep(rows, rng, docdraws):
    runs = [r for r in rows if r["set"] == "primary" and r["lineage"].startswith("P2-")]
    names = sorted({r["lineage"] for r in runs})

    def table(rs, ydraw=None):
        out = []
        for n in names:
            rr = {r["variety"]: r for r in rs if r["lineage"] == n}

            def Y(l):
                r = rr[l]
                if ydraw is None:
                    return r["Y"]
                ix = docdraws[l][ydraw]
                return 1000 * r["num"][ix].sum() / r["den"][ix].sum()

            ctrl = ("hi", "bn", "hi_latn")
            out.append(dict(run=n, share=rr["sw"]["share_sw"], X_sw=rr["sw"]["X"], Xk_sw=rr["sw"]["Xk"],
                            n_words_sw=rr["sw"]["n_words_teacher"], Y_sw=Y("sw"), Y_en=Y("en"),
                            dY=Y("sw") - np.mean([Y(l) for l in ctrl]),
                            dX=rr["sw"]["X"] - np.mean([rr[l]["X"] for l in ctrl]),
                            dXk=rr["sw"]["Xk"] - np.mean([rr[l]["Xk"] for l in ctrl])))
        return out

    def slopes(t, idx=None):
        t = t if idx is None else [t[i] for i in idx]
        f = {}
        for yk, xk in (("Y_sw", "X_sw"), ("dY", "dX"), ("Y_sw", "Xk_sw"), ("dY", "dXk")):
            x = np.array([r[xk] for r in t])
            y = np.array([r[yk] for r in t])
            f[f"{yk}~{xk}"] = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else np.nan
        x = np.array([r["share"] for r in t])
        f["X_sw~share"] = float(np.polyfit(x, [r["X_sw"] for r in t], 1)[0]) if np.ptp(x) > 0 else np.nan
        f["Xk_sw~share"] = float(np.polyfit(x, [r["Xk_sw"] for r in t], 1)[0]) if np.ptp(x) > 0 else np.nan
        return f

    t0 = table(runs)
    est = slopes(t0)
    draws = {k: [] for k in est}
    ri = rng.integers(len(names), size=(B_JOINT, len(names)))
    for b in range(B_JOINT):
        f = slopes(table(runs, b), ri[b])
        for k in draws:
            draws[k].append(f[k])
    out = {"runs": t0, "slopes": {}}
    for k, v in est.items():
        v2 = np.array(draws[k])
        v2 = v2[np.isfinite(v2)]
        out["slopes"][k] = {"estimate": v, "ci95": np.quantile(v2, [0.025, 0.975]).tolist(),
                            "frac_negative": float(np.mean(v2 < 0))}
    xs = np.array([r["X_sw"] for r in t0])
    ys = np.array([r["Y_sw"] for r in t0])
    out["spearman_Ysw_Xsw"] = spearman(xs, ys)
    out["spearman_dY_dX"] = spearman([r["dX"] for r in t0], [r["dY"] for r in t0])
    return out


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# --------------------------------------------------------------------------------------------------
# Analysis 2: TOST
# --------------------------------------------------------------------------------------------------
SERIES = {
    "0.5B|s0": (VOL / "main-small/apertus-0.5b", 0),
    "0.5B|s1": (VOL / "main-small/apertus-0.5b", 1),
    "1.5B|s0": (VOL / "large/apertus-1.5b", 0),
    "1.5B|s1": (VOL / "p2seed-large-v1/apertus-1.5b", 1),
}
MARGINS = (0.15, 0.25, 0.5)


def tost(zs):
    boots, est = {}, {}
    for key, (base, seed) in SERIES.items():
        gens = sorted(int(p.parent.name[3:]) for p in (base / f"A-s{seed}").glob("gen*/eval.json"))
        a = [rd(base / f"A-s{seed}/gen{g}/eval.json") for g in gens]
        r = [rd(base / f"R-s{seed}/gen{g}/eval.json") for g in gens]
        G = np.arange(1, len(gens) + 1, dtype=float)
        for li, l in enumerate(LANGS):
            z = zs[l]
            idx = np.flatnonzero(np.asarray(rd(base / f"gen0-default-s{seed}/eval.json")[l]["tail"], bool))
            D = np.array([np.asarray(x[l]["doc_sum"]) - np.asarray(y[l]["doc_sum"]) for x, y in zip(a, r)])
            nb = np.asarray(z["n_bytes"], float)

            def slope(ix):
                e = D[:, ix].sum(axis=1) / nb[ix].sum() / LOG2
                return float(G @ e / (G @ G))

            rng = np.random.default_rng(20261117 + 97 * li)  # identical to analysis_main.py:phase1
            bs = np.array([slope(rng.choice(idx, len(idx))) for _ in range(1000)])
            boots[(key, l)] = bs
            est[(key, l)] = slope(idx)
    out = {"method": "percentile bootstrap of slope_l / slope_en, independent document draws per variety "
                     "(analysis_main.py:phase1); TOST alpha=0.05 <=> 90% interval inside the margin", "cells": {}}
    for key in SERIES:
        for l in ("hi", "bn"):
            ratio = boots[(key, l)] / boots[(key, "en")]
            m = est[(key, l)] / est[(key, "en")]
            ci90 = np.quantile(ratio, [0.05, 0.95]).tolist()
            ci95 = np.quantile(ratio, [0.025, 0.975]).tolist()
            out["cells"][f"{key}|{l}"] = {
                "multiple": m, "ci90": ci90, "ci95": ci95,
                "pass_additive": {str(d): bool(1 - d < ci90[0] and ci90[1] < 1 + d) for d in MARGINS},
                "pass_log_symmetric": {str(d): bool(1 / (1 + d) < ci90[0] and ci90[1] < 1 + d) for d in MARGINS},
                "smallest_additive_margin_passing": float(max(1 - ci90[0], ci90[1] - 1)),
            }
    # Two-seed mean per size (draw k reuses the same document indices in both seeds).
    for size in ("0.5B", "1.5B"):
        for l in ("hi", "bn"):
            rs = [boots[(f"{size}|s{s}", l)] / boots[(f"{size}|s{s}", "en")] for s in (0, 1)]
            ratio = (rs[0] + rs[1]) / 2
            m = np.mean([est[(f"{size}|s{s}", l)] / est[(f"{size}|s{s}", "en")] for s in (0, 1)])
            ci90 = np.quantile(ratio, [0.05, 0.95]).tolist()
            out["cells"][f"{size}|mean|{l}"] = {
                "multiple": float(m), "ci90": ci90, "ci95": np.quantile(ratio, [0.025, 0.975]).tolist(),
                "pass_additive": {str(d): bool(1 - d < ci90[0] and ci90[1] < 1 + d) for d in MARGINS},
                "pass_log_symmetric": {str(d): bool(1 / (1 + d) < ci90[0] and ci90[1] < 1 + d) for d in MARGINS},
                "smallest_additive_margin_passing": float(max(1 - ci90[0], ci90[1] - 1)),
            }
    return out


# --------------------------------------------------------------------------------------------------
# Analysis 3: sampling model
# --------------------------------------------------------------------------------------------------
def sampling_model(rows):
    g0 = [r for r in rows if r["g"] == 0 and r["set"] in ("primary", "qwen")]
    out = {"equation": "P(type survives) = 1 - exp(-N kappa p); kappa = log(1-c_T)/log(1-c_R)", "gen0": {}}
    for lin in sorted({r["lineage"] for r in g0}):
        rr = {r["variety"]: r for r in g0 if r["lineage"] == lin}
        out["gen0"][lin] = {
            l: {"rel_coverage": rr[l]["X"], "kappa": float(np.exp(-rr[l]["Xk"])), "neg_log_kappa": rr[l]["Xk"],
                "gen1_erosion_mbpb": rr[l]["Y"], "n_words": rr[l]["n_words_teacher"]} for l in LANGS}
        out["gen0"][lin]["spearman_neglogkappa_vs_gen1"] = spearman(
            [rr[l]["Xk"] for l in LANGS], [rr[l]["Y"] for l in LANGS])
        out["gen0"][lin]["spearman_relcov_vs_gen1"] = spearman(
            [-rr[l]["X"] for l in LANGS], [rr[l]["Y"] for l in LANGS])
    sw = [(r["share_sw"], r["n_words_teacher"], r["X"], float(np.exp(-r["Xk"])), r["lineage"])
          for r in g0 if r["variety"] == "sw" and r["lineage"].startswith("P2-")]
    sw.sort()
    out["share_sweep_sw"] = [dict(share=a, n_words=b, rel_coverage=c, kappa=d, run=e) for a, b, c, d, e in sw]
    ks = np.array([s[3] for s in sw])
    xs = np.array([s[2] for s in sw])
    out["share_sweep_cv"] = {"kappa": float(ks.std() / ks.mean()), "rel_coverage": float(xs.std() / xs.mean())}
    out["share_sweep_range"] = {"kappa": [float(ks.min()), float(ks.max())],
                                "rel_coverage": [float(xs.min()), float(xs.max())]}
    sp = [spearman([s[1] for s in sw], ks), spearman([s[1] for s in sw], xs)]
    out["share_sweep_spearman_with_N"] = {"kappa": sp[0], "rel_coverage": sp[1]}
    return out


# --------------------------------------------------------------------------------------------------
def main():
    zs = {l: dict(np.load(META / f"{l}.npz")) for l in LANGS}
    rows = build(zs)
    rng = np.random.default_rng(SEED)
    docdraws = {}
    for li, l in enumerate(LANGS):
        tail = np.flatnonzero(zs[l]["tail"])
        r2 = np.random.default_rng([SEED, li])
        docdraws[l] = r2.integers(len(tail), size=(B_JOINT, len(tail)))
    sets = {
        "primary": [r for r in rows if r["set"] == "primary"],
        "plus_capfix_qg0": [r for r in rows if r["set"] in ("primary", "capqg0")],
        "plus_qwen": [r for r in rows if r["set"] in ("primary", "qwen")],
    }
    mech = {}
    for sname, rs in sets.items():
        for xkey in ("X", "Xk"):
            mech[f"{sname}|{xkey}"] = regress_set(rs, xkey, np.random.default_rng([SEED, len(rs), ord(xkey[-1])]),
                                                 docdraws)
    diag = {}
    prim = sets["primary"]
    subsets = {
        "phase1_only": [r for r in prim if r["lineage"].startswith("P1-")],
        "phase2_only": [r for r in prim if r["lineage"].startswith("P2-")],
        "first_steps_only": [r for r in prim if r["g"] == 0],
        "later_steps_only": [r for r in prim if r["g"] > 0],
    }
    for name, rs in subsets.items():
        diag[name] = regress_set(rs, "X", np.random.default_rng([SEED, 7, len(rs)]), docdraws,
                                 models={"M1": MODELS["M1"]})
        diag[name].pop("attenuation", None)
        diag[name].pop("attenuation_note", None)
    # Post hoc. The coverage control draws from a finite, legacy real-data slice.
    # Its final word count was not logged. Avoid this denominator and changing
    # token shares together, using the same document and run draws for both fits.
    native = [r for r in prim if r["lineage"].startswith("P2-native-")
              or (r["lineage"].startswith("P1-") and "-A-" in r["lineage"])]
    for key in ("X", "c_t"):
        fit = regress_set(native, key, np.random.default_rng([SEED, 7, len(native)]), docdraws)
        diag[f"fixed_mix|{key}"] = {k: fit[k] for k in
                                   ("n_obs", "n_clusters", "n_cells", "clusters", "x", "M1", "M1s")}
    table = [{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()
              if k not in ("num", "lev_num", "den")} for r in rows]
    out = {
        "note": "All analyses are exploratory (post hoc). See the pre-specification in analysis_mechanism.py.",
        "bootstrap": {"joint_draws": B_JOINT, "wild_draws": B_WILD, "seed": SEED},
        "mechanism": mech,
        "mechanism_post_run_diagnostics": diag,
        "share_sweep": sweep(rows, rng, docdraws),
        "tost": tost(zs),
        "sampling_model": sampling_model(rows),
        "transfers": table,
    }
    output("numbers/numbers_mechanism.json").write_text(json.dumps(out, indent=1, allow_nan=True, default=float) + "\n")


if __name__ == "__main__":
    main()
