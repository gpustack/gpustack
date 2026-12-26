"""What a real Server process does with its requests when it is told to end."""

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil
import pytest

from gpustack.api.auth import GATEWAY_ENTRY_TOKEN_HEADER
from gpustack.gateway.utils import router_header_key

# What s6 allows a Server before it stops the bundled database.
STOP_SECONDS = 5

SCRIPT = Path(__file__).with_name("stopping_server.py")
ENTRY = {
    router_header_key: "model-1-0.static",
    GATEWAY_ENTRY_TOKEN_HEADER: "entry-token",
}


class Process:
    def __init__(self, kind, database, gateway_mode="embedded"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = {**os.environ, "PYTHONPATH": str(SCRIPT.parents[2])}
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPT),
                str(self.port),
                kind,
                database,
                gateway_mode,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        self.lines = []
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self.until(self._answers, 60)
        if gateway_mode == "external":
            self.until(lambda: "refresh task started" in self.lines, 10)

    def _read(self):
        self.lines.extend(line.strip() for line in self.process.stdout)

    def _answers(self):
        assert self.process.poll() is None, self.lines
        try:
            return self.get("/healthz", {})[0] == 200
        except OSError:
            return False

    def until(self, condition, seconds=10):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, self.lines
            time.sleep(0.02)

    def get(self, path="/v1/chat/completions", headers=ENTRY):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def report(self, request_id):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            body = json.dumps([{"model": "m", "request_id": request_id}])
            headers = {"content-type": "application/json"}
            connection.request("POST", "/v2/usage/gateway-metrics", body, headers)
            return connection.getresponse().status
        finally:
            connection.close()

    @property
    def child(self):
        (line,) = [line for line in self.lines if line.startswith("child")]
        return int(line.split()[1])

    def ended(self):
        """Wait for the end, and return how long it took."""
        start = time.monotonic()
        self.process.wait(20)
        self._reader.join(5)
        return time.monotonic() - start


@pytest.fixture
def serve():
    started = []

    def start(kind, database="answers", gateway_mode="embedded"):
        started.append(Process(kind, database, gateway_mode))
        return started[-1]

    yield start
    for server in started:
        for line in [line for line in server.lines if line.startswith("child")]:
            if psutil.pid_exists(int(line.split()[1])):
                os.kill(int(line.split()[1]), signal.SIGKILL)
        if server.process.poll() is None:
            server.process.kill()
        server.process.wait()


def _wait_there(server, pool, count):
    waiting = [pool.submit(server.get) for _ in range(count)]
    server.until(lambda: server.lines.count("waits") == count)
    return waiting


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_requests_that_wait_are_answered_before_the_server_ends(serve, sig):
    server = serve("new")
    with ThreadPoolExecutor(20) as pool:
        waiting = _wait_there(server, pool, 20)
        server.process.send_signal(sig)
        answers = [request.result() for request in waiting]
    assert {status for status, _, _ in answers} == {503}
    assert all(h.get("x-gpustack-retry-elsewhere") == "true" for _, h, _ in answers)
    server.ended()
    assert "background task ended" in server.lines
    assert not psutil.pid_exists(server.child)


@pytest.mark.parametrize("kind", ["none", "old", "broken"])
def test_a_server_ends_without_a_gate_that_can_stop(serve, kind):
    server = serve(kind)
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "background task ended" in server.lines, 2)
    server.ended()
    assert not psutil.pid_exists(server.child)


def test_a_gate_that_never_ends_holds_the_server_up_for_a_fixed_time(serve):
    server = serve("stuck")
    start = time.monotonic()
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "background task ended" in server.lines)
    assert time.monotonic() - start < STOP_SECONDS
    server.ended()
    assert not psutil.pid_exists(server.child)


def test_a_second_signal_does_not_wait_for_the_gate(serve):
    server = serve("stuck")
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "stuck" in server.lines)
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: not psutil.pid_exists(server.child), 1.5)
    server.ended()
    assert "background task ended" not in server.lines
    assert not psutil.pid_exists(server.child)


def test_a_stream_does_not_hold_the_server_up(serve):
    server = serve("new")
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    connection.request("GET", "/stream")
    response = connection.getresponse()
    assert response.read(9) == b"data: 1\n\n"
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "background task ended" in server.lines, 3)
    server.ended()
    connection.close()


@pytest.mark.parametrize("database", ["answers", "slow"])
@pytest.mark.parametrize("kind", ["none", "new", "broken"])
def test_usage_reports_are_written_once_before_the_server_ends(serve, kind, database):
    server = serve(kind, database)
    assert [server.report(f"r{i}") for i in range(3)] == [200] * 3
    server.process.send_signal(signal.SIGTERM)
    server.ended()
    assert [line for line in server.lines if line.startswith("writ")] == ["written 3"]


@pytest.mark.parametrize("kind", ["none", "new", "stuck"])
def test_a_database_that_does_not_answer_holds_the_server_up_for_a_fixed_time(
    serve, kind
):
    server = serve(kind, "hangs")
    server.report("r")
    start = time.monotonic()
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "background task ended" in server.lines)
    assert time.monotonic() - start < STOP_SECONDS
    server.ended()
    assert server.lines.count("writing") == 1


def test_the_usage_of_a_request_that_is_cut_off_is_written_once(serve):
    server = serve("new")
    server.report("r")
    with ThreadPoolExecutor(1) as pool:
        pool.submit(server.get, "/metered", {})
        time.sleep(0.5)
        server.process.send_signal(signal.SIGTERM)
        server.ended()
    written = [line for line in server.lines if line.startswith("writ")]
    assert written == ["written 1", "written 1"]


def test_a_stream_and_a_database_that_both_hang_leave_time_to_stop(serve):
    server = serve("stuck", "hangs")
    server.report("r")
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    connection.request("GET", "/stream")
    assert connection.getresponse().read(9) == b"data: 1\n\n"
    start = time.monotonic()
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "background task ended" in server.lines)
    assert time.monotonic() - start < STOP_SECONDS
    server.ended()
    connection.close()


def test_reports_are_written_although_a_gate_never_ends(serve):
    server = serve("stuck")
    server.report("r")
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "written 1" in server.lines, 2)
    server.ended()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_external_mode_hands_back_waiting_requests_while_refresh_runs(serve, sig):
    server = serve("new", gateway_mode="external")
    with ThreadPoolExecutor(10) as pool:
        waiting = _wait_there(server, pool, 10)
        server.process.send_signal(sig)
        answers = [request.result() for request in waiting]
    assert {status for status, _, _ in answers} == {503}
    assert all(h.get("x-gpustack-retry-elsewhere") == "true" for _, h, _ in answers)
    server.ended()
    assert "refresh task ended" in server.lines
    assert "background task ended" in server.lines
    assert not psutil.pid_exists(server.child)


@pytest.mark.parametrize("database", ["answers", "slow"])
@pytest.mark.parametrize("kind", ["none", "new", "broken"])
def test_external_mode_writes_usage_reports_once_while_refresh_runs(
    serve, kind, database
):
    server = serve(kind, database, gateway_mode="external")
    assert [server.report(f"r{i}") for i in range(3)] == [200] * 3
    server.process.send_signal(signal.SIGTERM)
    server.ended()
    assert "refresh task ended" in server.lines
    assert [line for line in server.lines if line.startswith("writ")] == ["written 3"]


def test_external_mode_stream_does_not_hold_server_up_while_refresh_runs(serve):
    server = serve("new", gateway_mode="external")
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    connection.request("GET", "/stream")
    response = connection.getresponse()
    assert response.read(9) == b"data: 1\n\n"
    server.process.send_signal(signal.SIGTERM)
    server.until(lambda: "background task ended" in server.lines, 3)
    server.ended()
    assert "refresh task ended" in server.lines
    connection.close()
