import pytest

from churnops.data import FEATURES, generate, matrix_to_rows
from churnops.model import Scorer, train_all


@pytest.fixture(scope="session")
def trained():
    return train_all(n=3000, seed=42)


@pytest.fixture(scope="session")
def scorer(trained):
    fitted, _ = trained
    return Scorer(fitted["gradient_boosting"])


@pytest.fixture()
def sample_row():
    X, _ = generate(n=1, seed=123)
    return matrix_to_rows(X)[0]


@pytest.fixture()
def feature_names():
    return list(FEATURES)
