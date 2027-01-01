import numpy as np

from collapse import stats


def fake_eval(offset: float, n_docs: int = 100) -> dict:
    tail = [i < 10 for i in range(n_docs)]
    return {"x": {"doc_sum": [(2.0 + offset) * 10 if t else 10.0 for t in tail],
                  "doc_n": [10] * n_docs, "tail": tail}}


def test_slope_recovers_linear_erosion():
    arm = [fake_eval(0.1 * g) for g in range(4)]
    ctrl = [fake_eval(0.0) for _ in range(4)]
    r = stats.erosion_slope(arm, ctrl, "x", n_boot=50)
    assert abs(r["slope"] - 0.1) < 1e-9
    assert r["ci"][0] <= 0.1 <= r["ci"][1] + 1e-9


def test_no_control_uses_gen0():
    arm = [fake_eval(0.2 * g) for g in range(3)]
    r = stats.erosion_slope(arm, None, "x", n_boot=10)
    assert abs(r["slope"] - 0.2) < 1e-9


def test_default_denominator_matches_legacy_bootstrap_exactly():
    arm = [fake_eval(0.13 * g) for g in range(4)]
    ctrl = [fake_eval(0.01 * g) for g in range(4)]
    for g, ev in enumerate(arm):
        ev['x']['doc_sum'][0] += g * 0.7
    idx = np.arange(10)
    gs = np.arange(1, 4, dtype=float)

    def legacy(draw):
        ys = [stats.tail_nll(arm[g]['x'], draw) - stats.tail_nll(ctrl[g]['x'], draw)
              for g in range(1, 4)]
        return stats.slope_through_origin(gs, np.array(ys))

    rng = np.random.default_rng(19)
    expected = np.array([legacy(rng.choice(idx, len(idx), replace=True)) for _ in range(40)])
    result = stats.erosion_slope(arm, ctrl, 'x', n_boot=40, seed=19)
    assert result['slope'] == legacy(idx)
    np.testing.assert_array_equal(result['boots'], expected)


def test_per_document_denominator_uses_ratio_of_sums():
    arm = [fake_eval(0.2 * g) for g in range(3)]
    denominator = np.arange(1, 101, dtype=float) * 10
    result = stats.erosion_slope(arm, None, 'x', n_boot=30, denominator=denominator)
    assert np.isclose(result['slope'], 20 / denominator[:10].sum())
    assert result['ci'][0] < result['slope'] < result['ci'][1]


def test_explicit_token_denominator_matches_default():
    arm = [fake_eval(0.2 * g) for g in range(3)]
    default = stats.erosion_slope(arm, None, 'x', n_boot=30)
    explicit = stats.erosion_slope(arm, None, 'x', n_boot=30,
                                   denominator=np.array(arm[0]['x']['doc_n']))
    assert default['slope'] == explicit['slope']
    np.testing.assert_array_equal(default['boots'], explicit['boots'])


def test_denominator_rejects_misaligned_or_invalid_counts():
    import pytest

    arm = [fake_eval(0.2 * g) for g in range(3)]
    for bad in ([10] * 99, [10] * 99 + [0], [10] * 99 + [float('nan')],
                [10] * 99 + [-1]):
        with pytest.raises(ValueError, match='denominator'):
            stats.erosion_slope(arm, None, 'x', n_boot=10, denominator=bad)


def synthetic_heldout():
    """Tiny per-document fixture: deliberately nonconstant tokenizer fertility."""
    return {'n_targets': [10, 20, 30, 40], 'n_bytes': [20, 50, 80, 100],
            'n_chars': [15, 30, 50, 60], 'n_words': [3, 5, 8, 10],
            'ends_with_eos': [True, True, False, False], 'full_len': [10, 20, 80, 90]}


def test_heldout_byte_fixture_json_npz_and_alignment(tmp_path):
    import json
    import pytest
    from scripts.phase1_units import load_heldout

    fixture = synthetic_heldout()
    expected = np.array(fixture['n_targets'])
    with pytest.raises(FileNotFoundError, match='missing per-document'):
        load_heldout(tmp_path, 'x', expected)
    (tmp_path / 'x.json').write_text(json.dumps(fixture))
    loaded, paths = load_heldout(tmp_path, 'x', expected)
    np.testing.assert_array_equal(loaded['n_bytes'], fixture['n_bytes'])
    assert len(paths) == 1
    np.savez(tmp_path / 'x.npz', **fixture)
    loaded, paths = load_heldout(tmp_path, 'x', expected)
    assert len(paths) == 2
    with pytest.raises(ValueError, match='n_targets != doc_n'):
        load_heldout(tmp_path, 'x', expected + 1)
    wrong = dict(fixture, n_bytes=[20, 50, 80, 101])
    np.savez(tmp_path / 'x.npz', **wrong)
    with pytest.raises(ValueError, match='conflicting JSON and NPZ'):
        load_heldout(tmp_path, 'x', expected)


def test_heldout_byte_fixture_missing_arrays_fail_loudly(tmp_path):
    import json
    import pytest
    from scripts.phase1_units import load_heldout

    fixture = synthetic_heldout()
    incomplete = {k: v for k, v in fixture.items() if k != 'full_len'}
    (tmp_path / 'x.json').write_text(json.dumps(incomplete))
    with pytest.raises(ValueError, match='missing per-document arrays'):
        load_heldout(tmp_path, 'x', np.array(fixture['n_targets']))
    for bad in ([20, 50, 80], [20, 50, 80, 0], [20, 50, 80, 10.5]):
        (tmp_path / 'x.json').write_text(json.dumps(dict(fixture, n_bytes=bad)))
        with pytest.raises(ValueError, match='n_bytes'):
            load_heldout(tmp_path, 'x', np.array(fixture['n_targets']))


def test_synthetic_byte_slopes_bootstrap_and_unit_invariant_relative_view():
    from scripts.phase1_units import UNITS, fit_units

    fixture = {k: np.asarray(v) for k, v in synthetic_heldout().items()}
    n = fixture['n_targets']
    delta = np.array([1., 3., 2., 4.])
    ctrl = np.array([2 * n + g * 0.1 * n for g in range(4)])
    arm = ctrl + np.arange(4)[:, None] * delta
    mask = np.array([True, True, False, False])
    result = fit_units(arm, ctrl, fixture, mask, n_boot=100, seed=8, units=list(UNITS))
    token, byte = result['nats/token'], result['bits/byte']
    assert np.isclose(token['slope'], delta[mask].sum() / n[mask].sum())
    assert np.isclose(byte['slope'], delta[mask].sum() / fixture['n_bytes'][mask].sum() / np.log(2))
    assert np.isclose(byte['slope'], token['slope'] * n[mask].sum() / fixture['n_bytes'][mask].sum() / np.log(2))
    # The complete resampling distribution agrees with the generalized API.
    evals = lambda sums: [{'x': {'doc_sum': row.tolist(), 'doc_n': n.tolist(), 'tail': mask.tolist()}}
                         for row in sums]
    direct = stats.erosion_slope(evals(arm), evals(ctrl), 'x', n_boot=100, seed=8,
                                denominator=fixture['n_bytes'])
    np.testing.assert_allclose(byte['boots'], direct['boots'] / np.log(2), rtol=1e-12)
    assert byte['ci'][0] < byte['slope'] < byte['ci'][1]
    relative = result['relative_pct']
    expected = 100 * (arm[:, mask].sum(axis=1) / ctrl[:, mask].sum(axis=1) - 1)
    np.testing.assert_allclose(relative['erosion'], expected, atol=1e-12)
    for unit in ('nats/token', 'bits/byte', 'bits/character', 'bits/word'):
        r = result[unit]
        np.testing.assert_allclose(100 * (np.array(r['levels']) / r['control_levels'] - 1), expected,
                                   atol=1e-12)


def test_ratio_uses_independent_draws_and_marks_zero_denominator():
    from scripts.phase1_units import ratio_summary

    en = {'slope': 2., 'ci': [1., 3.], 'boots': np.array([1., 2., 3.])}
    other = {'slope': 4., 'ci': [2., 6.], 'boots': np.array([6., 4., 2.])}
    result = ratio_summary(other, en)
    assert result['ratio'] == 2
    np.testing.assert_allclose(result['ci'], np.percentile(other['boots'] / en['boots'], [2.5, 97.5]))
    zero = {'slope': 0., 'ci': [0., 0.], 'boots': np.zeros(3)}
    assert ratio_summary(other, zero)['ratio'] is None


def test_unit_analysis_covers_subsets_and_independent_language_resamples():
    from collapse.config import LANGS
    from scripts.phase1_units import compute_analysis

    n = np.array(synthetic_heldout()['n_targets'])
    tail = [True, True, False, False]
    make = lambda g: {l: {'doc_sum': (2 * n + g * np.array([1, 3, 2, 4])).tolist(),
                         'doc_n': n.tolist(), 'tail': tail} for l in LANGS}
    meta = {'model': 'synthetic', 'seed': 0, 'paths': [], 'control_paths': []}
    series = {'synthetic|A|s0': dict(meta, arm='A', arm_evals=[make(g) for g in range(3)],
                                   ctrl_evals=[make(0) for _ in range(3)]),
              'synthetic|R|s0': dict(meta, arm='R', arm_evals=[make(0) for _ in range(3)],
                                   ctrl_evals=[make(0) for _ in range(3)])}
    analysis, draws, units = compute_analysis(series, {}, n_boot=80)
    assert units == ['nats/token', 'relative_pct']
    assert set(analysis['synthetic|A|s0']['subsets']) == {'tail', 'head', 'all'}
    a = draws['synthetic|A|s0']['tail']
    assert not np.array_equal(a['en']['nats/token']['boots'], a['hi']['nats/token']['boots'])
    for subset in ('tail', 'head', 'all'):
        for unit in units:
            for row in analysis['synthetic|R|s0']['subsets'][subset][unit]['languages'].values():
                assert row['slope'] == 0
                assert row['ci'] == [0, 0]
                assert row['multiple_of_english']['ratio'] is None
