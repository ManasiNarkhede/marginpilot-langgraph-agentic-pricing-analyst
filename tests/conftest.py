import pytest

from marginpilot.datagen.generate import Dataset, generate


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return generate()
