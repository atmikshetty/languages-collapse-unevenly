"""Pre-registered H1 statistic: per-language slope of control-adjusted tail erosion.

e_l(g) = tail_arm(g) - tail_R(g); slope b_l is the least-squares fit through the origin over
g = 1..G. CIs come from resampling held-out tail documents (the same resampled doc set for
every generation and arm, so the comparison stays paired).
"""

from __future__ import annotations

import numpy as np


def tail_nll(ev_lang: dict, idx: np.ndarray) -> float:
    s = np.asarray(ev_lang["doc_sum"])[idx]
    n = np.asarray(ev_lang["doc_n"])[idx]
    return float(s.sum() / max(1, n.sum()))


def slope_through_origin(gs: np.ndarray, ys: np.ndarray) -> float:
    return float((gs * ys).sum() / (gs * gs).sum())


def erosion_slope(arm_evals: list[dict], ctrl_evals: list[dict] | None, lang: str,
                  n_boot: int = 1000, seed: int = 0,
                  denominator: np.ndarray | None = None) -> dict:
    """Fit erosion on the saved tail documents, paired across generations and arms.

    ``denominator`` optionally supplies one fixed count per held-out document in
    eval.json order (for example bytes). NLL sums remain in nats; callers convert
    to bits if needed. With None, use each eval's doc_n exactly as before.
    """
    tail_mask = np.asarray(arm_evals[0][lang]["tail"])
    tail_idx = np.flatnonzero(tail_mask)
    if denominator is not None:
        denominator = np.asarray(denominator, dtype=float)
        if denominator.shape != tail_mask.shape:
            raise ValueError("denominator must have one value per document in eval.json order")
        if not np.all(np.isfinite(denominator)) or np.any(denominator <= 0):
            raise ValueError("denominator counts must be finite and positive")

    def level(ev, idx):
        if denominator is None:
            return tail_nll(ev, idx)
        return float(np.asarray(ev["doc_sum"])[idx].sum() / denominator[idx].sum())

    G = len(arm_evals) - 1
    gs = np.arange(1, G + 1, dtype=float)

    def stat(idx):
        ys = []
        for g in range(1, G + 1):
            y = level(arm_evals[g][lang], idx)
            y -= level(ctrl_evals[g][lang], idx) if ctrl_evals else level(arm_evals[0][lang], idx)
            ys.append(y)
        return slope_through_origin(gs, np.array(ys))

    rng = np.random.default_rng(seed)
    point = stat(tail_idx)
    boots = np.array([stat(rng.choice(tail_idx, size=len(tail_idx), replace=True)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"slope": point, "ci": [float(lo), float(hi)], "boots": boots}


def slope_diff_ci(a: dict, b: dict) -> list[float]:
    """CI of slope_a - slope_b from paired bootstrap draws (same seed => same resamples per language
    only if the tail sets match; for different languages the draws are independent)."""
    d = a["boots"] - b["boots"]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
