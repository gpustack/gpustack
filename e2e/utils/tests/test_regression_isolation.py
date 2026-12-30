"""Guards keeping tests/regression outside the release trust chain.

The release matrix must never declare a regression case: the P0 scope
froze e2e/tests/regression/ entirely. This assertion turns that agreement
into a check that fails when someone adds a matrix case there.
"""

from e2e.utils.release_matrix import base_nodeid, load_release_matrix


def test_matrix_declares_no_regression_case():
    matrix = load_release_matrix()

    for case in matrix.cases:
        assert not base_nodeid(case.nodeid).startswith(
            "tests/regression/"
        ), f"{case.case_id} declares a regression nodeid"
