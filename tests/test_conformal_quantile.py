"""Unit tests for the exact split-conformal quantile formula (Richard's spec):

    k = floor(epsilon * (n + 1))
    tau = sorted_bad[k - 1] if k >= 1 else None (uncertified)

Exercised directly via conformal.quantile_tau -- a pure function over an
already-sorted list of floats, independent of any scorer/feature machinery.
"""

import math

import pytest

from careerops.apply import conformal


def _manual_tau(sorted_bad, epsilon):
    n = len(sorted_bad)
    k = math.floor(epsilon * (n + 1))
    if k < 1:
        return None
    return sorted_bad[k - 1]


@pytest.mark.parametrize("epsilon", [0.5, 0.25, 0.1, 0.05, 0.02, 0.3333])
@pytest.mark.parametrize("n", [1, 2, 5, 10, 22, 49, 50, 100])
def test_quantile_tau_matches_manual_formula(epsilon, n):
    sorted_bad = [float(i) for i in range(n)]  # already ascending, distinct values
    tau, certified = conformal.quantile_tau(sorted_bad, epsilon)
    expected = _manual_tau(sorted_bad, epsilon)
    assert tau == expected
    assert certified == (expected is not None)


def test_quantile_tau_k_zero_is_uncertified_none():
    # epsilon small, n small -> k = floor(eps*(n+1)) == 0.
    tau, certified = conformal.quantile_tau([0.1, 0.2, 0.3], epsilon=0.02)
    assert tau is None
    assert certified is False


def test_quantile_tau_empty_bad_list_is_uncertified():
    tau, certified = conformal.quantile_tau([], epsilon=0.5)
    assert tau is None
    assert certified is False


def test_quantile_tau_picks_the_kth_smallest_value():
    sorted_bad = [10.0, 20.0, 30.0, 40.0, 50.0]  # n=5
    # epsilon=0.5 -> k = floor(0.5*6) = 3 -> tau = sorted_bad[2] = 30.0
    tau, certified = conformal.quantile_tau(sorted_bad, epsilon=0.5)
    assert certified is True
    assert tau == 30.0


# --------------------------------------------------------------------------- #
# N_min <-> quantile_tau consistency: N_min(epsilon) is exactly the smallest n
# at which quantile_tau stops returning (None, False).
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("epsilon", [0.5, 0.25, 0.1, 0.05, 0.02, 0.01])
def test_n_min_is_the_exact_certification_boundary(epsilon):
    n_min = conformal.N_min(epsilon)

    below = [0.0] * max(0, n_min - 1)
    _, certified_below = conformal.quantile_tau(sorted(below), epsilon)
    assert certified_below is False, f"n={len(below)} < N_min={n_min} must be uncertified"

    at_min = [0.0] * n_min
    _, certified_at = conformal.quantile_tau(sorted(at_min), epsilon)
    assert certified_at is True, f"n={n_min} == N_min must certify"


def test_n_min_epsilon_002_matches_expected_49():
    # This is the concrete value the real career.db calibration run is
    # expected to hit (Richard's honest-outcome prediction: ~22 gate-eligible
    # bad_fill rows at eps=0.02, well under N_min=49 -> nothing certifies).
    assert conformal.N_min(0.02) == 49


def test_n_min_rejects_non_positive_epsilon():
    with pytest.raises(ValueError):
        conformal.N_min(0.0)
    with pytest.raises(ValueError):
        conformal.N_min(-0.1)


# --------------------------------------------------------------------------- #
# FIX 11 regression: epsilon >= 1 (or right at the boundary where
# floor(epsilon*(n+1)) lands on n+1) must never IndexError. k = floor(eps *
# (n+1)) can reach n+1, one past the last valid 1-based index into
# sorted_bad, and sorted_bad[k-1] == sorted_bad[n] raised IndexError.
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("epsilon", [1.0, 1.5, 2.0, 10.0])
@pytest.mark.parametrize("n", [1, 2, 5, 49])
def test_quantile_tau_epsilon_ge_one_does_not_raise(epsilon, n):
    sorted_bad = [float(i) for i in range(n)]
    tau, certified = conformal.quantile_tau(sorted_bad, epsilon)
    # Clamped to the highest (most conservative) available threshold.
    assert tau == sorted_bad[-1]
    assert certified is True


def test_quantile_tau_epsilon_ge_one_with_empty_list_is_uncertified():
    tau, certified = conformal.quantile_tau([], epsilon=1.0)
    assert tau is None
    assert certified is False
    tau, certified = conformal.quantile_tau([], epsilon=5.0)
    assert tau is None
    assert certified is False


def test_quantile_tau_default_epsilon_unaffected_by_clamp():
    # Sanity: the default epsilon=0.02 behavior (well under 1) is untouched --
    # the clamp only ever engages once k would otherwise exceed n.
    sorted_bad = [float(i) for i in range(100)]
    tau, certified = conformal.quantile_tau(sorted_bad, epsilon=0.02)
    assert certified is True
    assert tau == _manual_tau(sorted_bad, 0.02)
