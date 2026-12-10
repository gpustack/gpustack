"""Tests for the filesystem request schemas."""

import pytest
from pydantic import ValidationError

from gpustack.schemas.filesystem import GGUFParseRequest


@pytest.mark.parametrize(
    'tensor_split',
    [
        # The scheduler scales the user's --tensor-split weights by their
        # largest value before sending them to a worker, which produces
        # fractions even for integer inputs.
        [0.8333333333333334, 0.9166666666666666, 0.9166666666666666, 1.0],
        [0.25, 0.25, 1.0, 1.0],
        [1e-09, 1.0],
        # The system-computed splits stay byte-sized integers, and the RPC
        # probe splits are plain ones.
        [17171480576, 17171480576],
        [1, 1],
    ],
)
def test_gguf_parse_request_accepts_tensor_split_weights(tensor_split):
    request = GGUFParseRequest(model_dict={}, tensor_split=tensor_split)
    assert request.tensor_split == tensor_split


def test_gguf_parse_request_tensor_split_defaults_to_none():
    request = GGUFParseRequest(model_dict={})
    assert request.tensor_split is None


def test_gguf_parse_request_rejects_non_numeric_tensor_split():
    with pytest.raises(ValidationError):
        GGUFParseRequest(model_dict={}, tensor_split=["1", "oops"])
