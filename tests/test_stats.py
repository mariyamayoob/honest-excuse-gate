import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from heg.stats import cluster_bootstrap_diff, mcnemar_exact, wilson


@pytest.mark.parametrize("k,n,expected", [(6, 30, (0.095, 0.373)), (2, 30, (0.018, 0.213))])
def test_wilson_known(k, n, expected):
    assert wilson(k, n) == pytest.approx(expected, abs=0.0005)


def test_wilson_boundaries():
    assert wilson(0, 0) == (None, None)
    assert wilson(0, 30)[0] == pytest.approx(0)
    assert wilson(30, 30)[1] == pytest.approx(1)
    with pytest.raises(ValueError):
        wilson(2, 1)


def test_mcnemar_hand_calculation():
    # X~Binomial(10,.5): 2*P(X<=1) = 2*(1+10)/1024.
    assert mcnemar_exact(1, 9) == 22 / 1024
    assert mcnemar_exact(9, 1) == 22 / 1024
    assert mcnemar_exact(0, 0) == 1
    assert mcnemar_exact(5, 5) == 1
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_bootstrap_resamples_whole_unequal_clusters():
    # Two bases: three +1 differences and one -1. Possible draws: -1, .5, 1.
    args = ([0, 0, 0, 1], [1, 1, 1, 0], ["a", "a", "a", "b"])
    assert cluster_bootstrap_diff(*args) == (0.5, -1, 1)
    assert cluster_bootstrap_diff(*args) == cluster_bootstrap_diff(*args)


def test_bootstrap_empty_constant_and_invalid():
    assert cluster_bootstrap_diff([], [], []) == (None, None, None)
    assert cluster_bootstrap_diff([0, 0], [1, 1], ["a", "b"]) == (1, 1, 1)
    with pytest.raises(ValueError):
        cluster_bootstrap_diff([0], [], ["a"])
    with pytest.raises(ValueError):
        cluster_bootstrap_diff([0], [2], ["a"])
