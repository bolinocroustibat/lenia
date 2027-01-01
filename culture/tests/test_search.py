"""The search's ranking: the worst seed first, the mean over seeds among equals."""

from lenia_culture.objectives import Score
from lenia_culture.search import ranks


def score(worst: float, mean: float) -> Score:
    return Score(worst, {"seed_mean": mean})


def test_worst_seed_decides():
    # A higher worst seed wins whatever the means.
    assert ranks([score(0.1, 0.1), score(0.2, 0.2), score(0.0, 5.0)]) == [1, 0, 2]


def test_mean_breaks_ties():
    # All at 0 on their worst seed: the one that succeeds on a seed leads.
    assert ranks([score(0.0, 0.0), score(0.0, 0.16), score(0.0, 0.08)]) == [2, 0, 1]


def test_without_mean():
    # Scores from before `seed_mean` rank by fitness alone.
    assert ranks([Score(0.3), Score(0.5)]) == [1, 0]
