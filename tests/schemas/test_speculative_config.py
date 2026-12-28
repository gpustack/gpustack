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


@pytest.mark.parametrize("algorithm", ["deepseek_mtp", "qwen3_next_mtp"])
def test_a_backend_s_own_algorithm_is_taken(algorithm):
    assert SpeculativeConfig(algorithm=algorithm).algorithm == algorithm


@pytest.mark.parametrize(
    "algorithm", ["eagle-3", "eagle 3", "3eagle", "ngram;", 0, True, ["mtp"]]
)
def test_invalid_algorithm_names_are_rejected(algorithm):
    with pytest.raises(ValueError, match="is not a speculative decoding algorithm"):
        SpeculativeConfig(algorithm=algorithm)
