from setproctitle import getproctitle


def test_process_title_does_not_track_individual_tests() -> None:
    assert not getproctitle().startswith("[pytest-xdist running]")
