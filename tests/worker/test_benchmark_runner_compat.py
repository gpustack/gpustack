"""Completed-count sampling keeps planned cancellations out of failure decisions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gpustack.worker.benchmark import analysis
from gpustack.worker.benchmark.request_stats import success_rate, unplanned_incomplete
from gpustack.worker.benchmark_manager import BenchmarkManager, CollectedResults
from gpustack.worker.schemas.benchmark_runner import GenerativeBenchmarksReport


@pytest.fixture
def report_data():
    path = Path(__file__).parents[1] / 'fixtures/benchmark/runner_min_requests.json'
    report = json.loads(path.read_text())
    point = report['benchmarks'][0]
    totals = point['metrics']['request_totals']
    point['termination'] = {
        'reason': 'min_requests',
        'requested': 50,
        'processed': 50,
        'cancelled_at_boundary': totals['incomplete'],
    }
    return report


@pytest.mark.parametrize('with_scheduler', [True, False])
def test_producer_termination_preserves_original_counts(report_data, with_scheduler):
    point = report_data['benchmarks'][0]
    if not with_scheduler:
        point.pop('scheduler_state')
    point['requests_truncated']['incomplete'] = []

    report = GenerativeBenchmarksReport.model_validate(report_data)
    row = report.to_results()[0]
    original = point['metrics']['request_totals']
    assert row['request_total'] == original['total']
    assert row['request_successful'] == original['successful']
    assert row['request_incomplete'] == original['incomplete']
    assert row['request_errored'] == original['errored']
    assert row['raw_metrics']['termination'] == point['termination']
    assert success_rate(row) == 1.0


def test_producer_cancellation_count_is_independent_of_summary_sample_limit(
    report_data, tmp_path, monkeypatch
):
    point = report_data['benchmarks'][0]
    totals = point['metrics']['request_totals']
    totals.update(incomplete=26, total=totals['successful'] + 26)
    point['termination']['cancelled_at_boundary'] = 25
    summary_path = tmp_path / '12__p0.json'
    summary_path.write_text(json.dumps(report_data))

    reads = []
    original_open = Path.open

    def track_reads(path, *args, **kwargs):
        reads.append(path)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', track_reads)
    row = GenerativeBenchmarksReport.load_file(summary_path).to_results()[0]

    assert row['raw_metrics']['termination']['cancelled_at_boundary'] == 25
    assert unplanned_incomplete(row) == 1
    assert reads == [summary_path]


def test_legacy_report_keeps_raw_counts_without_inferring_cancellations(
    report_data, tmp_path, monkeypatch
):
    point = report_data['benchmarks'][0]
    point.pop('termination')
    summary_path = tmp_path / '12.json'
    summary_path.write_text(json.dumps(report_data))
    full_path = tmp_path / '12.full.json'
    full_path.write_text(json.dumps(report_data))
    original_open = Path.open

    def no_full_reads(path, *args, **kwargs):
        assert path != full_path
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', no_full_reads)
    report = GenerativeBenchmarksReport.load_file(summary_path)
    row = report.to_results()[0]
    assert row['raw_metrics']['termination'] == {
        'reason': 'min_requests',
        'requested': 50,
        'processed': 50,
    }
    assert unplanned_incomplete(row) == row['request_incomplete']
    assert success_rate(row) == pytest.approx(
        row['request_successful'] / row['request_total']
    )
    assert object.__new__(BenchmarkManager)._load_request_samples(report)[1]


@pytest.mark.parametrize(
    'override',
    [
        {'cancelled_at_boundary': -1},
        {'cancelled_at_boundary': True},
        {'cancelled_at_boundary': '9'},
        {'cancelled_at_boundary': 9.5},
        {'cancelled_at_boundary': 12},
        {'requested': True},
        {'requested': 0},
        {'processed': 49},
        {'processed': 51},
        {'reason': 'max_requests'},
    ],
)
def test_invalid_producer_evidence_keeps_measured_counts(report_data, override):
    point = report_data['benchmarks'][0]
    point['termination'].update(override)
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert 'cancelled_at_boundary' not in row['raw_metrics']['termination']
    assert unplanned_incomplete(row) == row['request_incomplete']


def test_producer_count_cannot_exceed_available_requests(report_data):
    point = report_data['benchmarks'][0]
    totals = point['metrics']['request_totals']
    totals['errored'] += 1
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert 'cancelled_at_boundary' not in row['raw_metrics']['termination']


def test_malformed_optional_termination_does_not_discard_point(report_data):
    report_data['benchmarks'][0]['termination'] = 'invalid'
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert row['rate'] == 16
    assert 'cancelled_at_boundary' not in row['raw_metrics']['termination']


def test_competing_end_processing_reason_disables_exclusion(report_data):
    state = report_data['benchmarks'][0]['scheduler_state']
    state['end_processing_constraints']['max_duration'] = {
        'request_processing': 'stop_all',
        'metadata': {},
    }
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert 'cancelled_at_boundary' not in row['raw_metrics']['termination']


def test_healthy_completed_count_point_meets_slo_and_has_no_failure_warning(
    report_data,
):
    report = GenerativeBenchmarksReport.model_validate(report_data)
    rows = report.to_results()
    benchmark = SimpleNamespace(
        auto_tune=True, slo_avg_ttft_ms=10000.0, max_points=18, upper_bound=16
    )
    assert analysis.success_ok(rows[0])
    primary, _ = analysis.select_result_points(benchmark, rows)
    assert primary['rate'] == 16
    best = analysis.compute_best_points(benchmark, rows)
    validity = analysis.compute_validity(benchmark, rows, best)
    codes = {warning['code'] for warning in validity['warnings']}
    assert 'point_high_error' not in codes
    assert 'slo_never_met' not in codes


@pytest.mark.parametrize('reason', ['max_duration', 'max_errors', 'requests_exhausted'])
def test_other_stop_reasons_keep_incomplete_requests_in_success_rate(
    report_data, reason
):
    report_data['benchmarks'][0]['scheduler_state']['end_processing_constraints'] = {
        reason: {
            'request_processing': 'stop_local',
            'metadata': {'processed_requests': 50},
        }
    }
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert not analysis.success_ok(row)
    assert 'cancelled_at_boundary' not in row['raw_metrics']['termination']
    assert row['raw_metrics']['termination']['requested'] == 50


def test_unconfirmed_completed_target_does_not_exempt_cancellations(report_data):
    action = report_data['benchmarks'][0]['scheduler_state'][
        'end_processing_constraints'
    ]['min_requests']
    action['metadata']['processed_exceeded'] = False
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert not analysis.success_ok(row)


def test_parent_termination_works_for_a_point_without_metrics(report_data):
    report = GenerativeBenchmarksReport.model_validate(report_data)
    report.benchmarks.append(report.benchmarks[0].model_copy(update={'metrics': None}))

    raw = report.to_metrics().raw_metrics
    assert raw['termination']['cancelled_at_boundary'] > 0
    assert raw['benchmarks'][1]['termination'] == {
        'reason': 'min_requests',
        'requested': 50,
        'processed': 50,
    }


def test_created_count_reports_retain_their_failure_accounting(report_data):
    state = report_data['benchmarks'][0]['scheduler_state']
    for key in (
        'scheduler_constraints',
        'end_queuing_constraints',
        'end_processing_constraints',
    ):
        actions = state[key]
        action = actions.pop('min_requests')
        action['metadata']['max_requests'] = action['metadata'].pop('min_requests')
        actions['max_requests'] = action
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert row['raw_metrics']['termination']['reason'] == 'max_requests'
    assert row['raw_metrics']['termination']['requested'] == 50
    assert 'cancelled_at_boundary' not in row['raw_metrics']['termination']
    assert not analysis.success_ok(row)


@pytest.mark.parametrize('with_evidence', [True, False])
def test_only_marked_cleanup_is_omitted_from_failure_samples(
    report_data, with_evidence
):
    point = report_data['benchmarks'][0]
    # Diagnostic cleanup outside the measurement window can be marked even
    # when there were no measured cancellations. Unmarked samples stay visible.
    point['termination']['cancelled_at_boundary'] = 0
    if not with_evidence:
        point.pop('termination')

    def sample(name, status, error, **fields):
        return {
            'request_id': name,
            'info': {'status': status, 'error': error},
            'input_metrics': {},
            'output_metrics': {},
            **fields,
        }

    point['requests_truncated']['errored'] = [
        sample('errored', 'errored', 'HTTP 429', sampling_boundary_cancelled=True)
    ]
    point['requests_truncated']['incomplete'] = [
        sample(
            'boundary',
            'cancelled',
            'Request was cancelled',
            sampling_boundary_cancelled=True,
        ),
        sample('before', 'cancelled', 'Request was cancelled'),
        sample(
            'invalid-flag',
            'cancelled',
            'Request was cancelled',
            sampling_boundary_cancelled=1,
        ),
        sample('failure', 'cancelled', 'Upstream disconnected'),
    ]
    report = GenerativeBenchmarksReport.model_validate(report_data)
    manager = object.__new__(BenchmarkManager)
    errors, incomplete = manager._load_request_samples(report)
    assert [sample.request_id for sample in errors] == ['errored']
    expected = ['before', 'invalid-flag', 'failure']
    if not with_evidence:
        expected.insert(0, 'boundary')
    assert [sample.request_id for sample in incomplete] == expected


def test_server_errors_still_fail_the_success_floor(report_data):
    totals = report_data['benchmarks'][0]['metrics']['request_totals']
    totals['successful'] -= 4
    totals['errored'] += 4
    row = GenerativeBenchmarksReport.model_validate(report_data).to_results()[0]
    assert not analysis.success_ok(row)


@pytest.mark.parametrize('cancelled', [-1, True, 11.5, 1000])
def test_invalid_exclusion_metadata_does_not_improve_success_rate(cancelled):
    row = {
        'request_total': 65,
        'request_successful': 54,
        'request_errored': 0,
        'request_incomplete': 11,
        'raw_metrics': {
            'termination': {
                'reason': 'min_requests',
                'cancelled_at_boundary': cancelled,
            }
        },
    }
    assert not analysis.success_ok(row)


def test_parent_metrics_retain_representative_termination(report_data):
    report = GenerativeBenchmarksReport.model_validate(report_data)
    metrics = report.to_metrics()
    termination = metrics.raw_metrics['termination']
    assert termination['reason'] == 'min_requests'
    assert termination['cancelled_at_boundary'] == metrics.request_incomplete
    assert 'scheduler_state' not in metrics.raw_metrics['benchmarks'][0]
    assert metrics.raw_metrics['benchmarks'][0]['termination'] == termination


@pytest.mark.parametrize('with_results', [True, False])
@pytest.mark.parametrize('errored', [0, 4])
def test_completion_messages_exclude_only_planned_cancellations(
    report_data, with_results, errored
):
    totals = report_data['benchmarks'][0]['metrics']['request_totals']
    totals['successful'] -= errored
    totals['errored'] += errored
    report = GenerativeBenchmarksReport.model_validate(report_data)
    metrics = report.to_metrics()
    rows = report.to_results() if with_results else []
    manager = object.__new__(BenchmarkManager)
    collected = CollectedResults(
        results=rows, metrics=metrics, report=report, loaded=1, skipped=0
    )
    messages = []
    uploaded = []
    manager._collect_results = lambda benchmark: collected
    manager._load_request_samples = lambda *args, **kwargs: ([], [])
    manager._log_request_failures_if_any = lambda **kwargs: None
    manager._post_metrics_and_results = lambda benchmark, m, results: uploaded.append(m)
    manager._write_best_points_and_validity = lambda *args, **kwargs: None
    manager._retry_sync = lambda operation, **kwargs: operation()
    manager._update_benchmark_state_sync = (
        lambda benchmark_id, **kwargs: messages.append(kwargs['state_message'])
    )

    manager._sync_benchmark_metrics(SimpleNamespace(id=1, name='healthy'))

    assert uploaded[0].request_incomplete == totals['incomplete']
    if errored:
        assert len(messages) == 1
        assert 'errored=4, incomplete=0' in messages[0]
    else:
        assert messages == []
