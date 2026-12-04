import pytest

from gpustack.schemas.models import SpeculativeAlgorithmEnum, SpeculativeConfig


@pytest.mark.parametrize(
    "algorithm, stored",
    [
        (SpeculativeAlgorithmEnum.EAGLE3, "eagle3"),
        ("mtp", "mtp"),
        ("DFLASH", "dflash"),
        (" DSpark ", "dspark"),
        ("", None),
        (None, None),
    ],
)
def test_an_algorithm_is_stored_by_its_lower_cased_name(algorithm, stored):
    assert SpeculativeConfig(algorithm=algorithm).algorithm == stored
