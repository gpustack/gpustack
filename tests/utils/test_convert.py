import zlib

import pytest

from gpustack.utils.convert import inflate_data


def deflate(data: bytes) -> bytes:
    compressor = zlib.compressobj(9, zlib.DEFLATED, -zlib.MAX_WBITS)
    return compressor.compress(data) + compressor.flush()


@pytest.mark.parametrize(
    "compressed,error",
    [
        (deflate(b"a" * 1024), None),
        (deflate(b"a" * 1025), ValueError),
        (deflate(b"a" * 1024)[:-2], zlib.error),
    ],
    ids=["at-limit", "over-limit", "truncated"],
)
def test_inflate_data_bounds_output(compressed, error):
    if error is None:
        assert inflate_data(compressed, max_size=1024) == b"a" * 1024
    else:
        with pytest.raises(error):
            inflate_data(compressed, max_size=1024)
