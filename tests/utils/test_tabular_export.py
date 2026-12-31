"""Writer-level tests for the export file formats.

These cover what only the writer can get wrong: what a value becomes once it
is a cell. The route tests above them check which values are chosen.
"""

import asyncio
import csv
import io
import threading
import time
import re
import zipfile
from datetime import date, datetime
from unittest.mock import patch

import pytest

from gpustack.utils import tabular_export

from gpustack.utils.tabular_export import (
    ExportStageTimer,
    build_xlsx,
    stream_csv,
    stream_zip,
    take_rows,
)


async def _rows(rows):
    for row in rows:
        yield row


def _sheet_xml(payload: bytes, index: int = 1) -> str:
    return (
        zipfile.ZipFile(io.BytesIO(payload))
        .read(f"xl/worksheets/sheet{index}.xml")
        .decode()
    )


def _workbook_names(payload: bytes) -> list:
    xml = zipfile.ZipFile(io.BytesIO(payload)).read("xl/workbook.xml").decode()
    return re.findall(r'<sheet name="([^"]+)"', xml)


@pytest.mark.asyncio
async def test_a_name_that_looks_like_a_formula_is_written_as_text():
    """Entity names are not character-restricted, so they must not be code.

    ``xlsxwriter.write()`` type-guesses, and one of its guesses is that a
    string starting with ``=`` is a formula. API key and volume names reach
    these cells verbatim, so that guess turns "name your key
    ``=HYPERLINK(...)``" into code that runs when an operator opens the
    workbook.
    """
    payload = await build_xlsx(
        [
            (
                "s",
                ["Name"],
                _rows([['=HYPERLINK("http://evil.example","x")'], ["=1+1"]]),
            )
        ]
    )
    xml = _sheet_xml(payload)

    assert "<f>" not in xml  # no formula cell anywhere
    assert 'HYPERLINK("http://evil.example","x")' in xml


@pytest.mark.asyncio
async def test_cells_keep_the_type_they_came_with():
    payload = await build_xlsx(
        [
            (
                "s",
                ["Date", "When", "Flag", "Count", "Ratio", "Text"],
                _rows(
                    [
                        [
                            date(2026, 8, 2),
                            datetime(2026, 8, 2, 13, 30),
                            True,
                            42,
                            1.5,
                            "007",
                        ]
                    ]
                ),
            )
        ]
    )
    xml = _sheet_xml(payload)
    row = re.search(r'<row r="2".*?</row>', xml).group(0)

    assert 't="b"' in row  # bool stayed a bool, not the number 1
    assert "<v>42</v>" in row and "<v>1.5</v>" in row
    # A numeric-looking id keeps its leading zero instead of becoming 7.
    assert "<t>007</t>" in row


@pytest.mark.asyncio
async def test_duplicate_sheet_names_do_not_abort_the_workbook():
    """Sheet names are localized display strings; two can be the same.

    xlsxwriter rejects a duplicate (case-insensitively), which would turn a
    request the server already accepted into a 500 halfway through writing.
    The data is unaffected — only the label needs to differ.
    """
    payload = await build_xlsx(
        [
            ("用量", ["A"], _rows([["x"]])),
            ("用量", ["A"], _rows([["y"]])),
            ("用量", ["A"], _rows([["z"]])),
        ]
    )

    names = _workbook_names(payload)
    assert len(names) == 3 and len(set(names)) == 3
    assert names[0] == "用量"
    # Every sheet still carries its own rows.
    assert "<t>y</t>" in _sheet_xml(payload, 2)


@pytest.mark.asyncio
async def test_long_sheet_names_stay_within_excels_limit_after_deduping():
    long_name = "a" * 40
    payload = await build_xlsx(
        [(long_name, ["A"], _rows([["x"]])), (long_name, ["A"], _rows([["y"]]))]
    )

    names = _workbook_names(payload)
    assert all(len(name) <= 31 for name in names)
    assert len(set(names)) == 2


@pytest.mark.asyncio
async def test_xlsx_dates_carry_a_number_format():
    """A date cell without a number format opens as "46246" in Excel.

    That serial IS what the file stores — how it reads is a property of the
    cell, not of the value — so every date has to be written with a format
    attached. Regression: the whole Date and Last Active columns arrived as
    five-digit numbers once xlsx became the default format again.
    """

    data = await build_xlsx(
        [
            (
                "s",
                ["Date", "Last Active", "Total"],
                _rows([[date(2026, 8, 12), datetime(2026, 8, 12, 10, 30), 42]]),
            )
        ]
    )

    archive = zipfile.ZipFile(io.BytesIO(data))
    styles = archive.read("xl/styles.xml").decode()
    sheet = _sheet_xml(data)
    # Day precision for a date; a rollup instant keeps its time of day.
    assert 'formatCode="yyyy-mm-dd"' in styles
    assert 'formatCode="yyyy-mm-dd hh:mm:ss"' in styles
    # Style 0 is General — the state this test exists to catch. A number keeps
    # it, and must: reformatting metrics would break their summability.
    assert re.search(r'<c r="A2" s="[1-9]', sheet)
    assert re.search(r'<c r="B2" s="[1-9]', sheet)
    assert '<c r="C2"><v>42</v></c>' in sheet
    # A formatted date is useless in a column too narrow for it: Excel refuses
    # to clip a number the way it clips text and renders "########" instead.
    # So the date columns are widened to fit, which needs the widths set
    # before the first cell is written.
    widths = [float(w) for w in re.findall(r'<col [^>]*width="([\d.]+)"', sheet)]
    assert widths[0] >= 12  # yyyy-mm-dd
    assert widths[1] >= 21  # yyyy-mm-dd hh:mm:ss
    # The peeked-at row must still reach the sheet — header plus both rows.
    assert sheet.count('<row r=') == 2


def test_stage_timer_charges_unmeasured_time_to_downstream():
    """Time nobody claimed must surface, not vanish.

    This is the whole point of the timer: an export generator idles at
    ``yield`` while the CSV writer and the client's socket do the work, and a
    naive total charges that idling to the query. ``downstream`` is derived
    from the total rather than measured, so unattributed time is visible by
    construction.
    """
    timer = ExportStageTimer()
    with timer.stage("aggregate"):
        time.sleep(0.05)
    with timer.stage("build"):
        time.sleep(0.01)
    with timer.stage("build"):  # repeat calls accumulate into one number
        time.sleep(0.01)
    time.sleep(0.05)  # unmeasured: stands in for suspension at yield

    stages = timer.breakdown()

    assert stages["aggregate"] >= 0.05
    assert stages["build"] >= 0.02  # both blocks, summed into one number
    assert stages["downstream"] >= 0.04
    assert stages["total"] >= stages["aggregate"] + stages["build"]
    # Rendered for humans, so the log line is checked too — one decimal, and
    # the remainder named rather than left to be inferred from a subtraction.
    assert "downstream=" in timer.summary() and "aggregate=0.1s" in timer.summary()


def test_stage_timer_separates_waiting_for_cpu_from_using_it():
    """Sleeping burns wall time; spinning burns CPU. The log must tell them
    apart, because "slow" means opposite things in the two cases: a stage with
    cpu ≈ wall is executing too much work, while cpu ≪ wall means the process
    never got the CPU and no amount of code tuning would move it.
    """
    timer = ExportStageTimer()
    with timer.stage("waiting"):
        time.sleep(0.2)
    waiting = timer.breakdown()
    assert waiting["waiting"] >= 0.15
    assert waiting["cpu"] < 0.1

    timer = ExportStageTimer()
    with timer.stage("working"):
        cpu_deadline = time.thread_time() + 0.1
        while time.thread_time() < cpu_deadline:
            pass
    working = timer.breakdown()
    assert working["cpu"] >= 0.1
    assert working["working"] >= 0.09


@pytest.mark.asyncio
async def test_csv_writes_a_bom_a_header_and_a_trailer():
    chunks = [
        chunk
        async for chunk in stream_csv(["A", "B"], _rows([[1, None]]), trailer="rows=1")
    ]
    text = b"".join(chunks).decode("utf-8-sig")

    # The trailer is padded to the header width: CSV has no comment syntax, so
    # a one-field last line is a parse error for a strict reader.
    assert text.splitlines() == ["A,B", "1,", "# rows=1,"]


@pytest.mark.asyncio
async def test_csv_neutralizes_a_name_that_looks_like_a_formula():
    """CSV is the format users double-click, so it needs xlsx's defence too.

    A volume or API key may be named ``=HYPERLINK("http://…")``, and Excel
    evaluates a leading ``=`` in a CSV field whether or not it is quoted. The
    apostrophe makes the cell text; a negative NUMBER is untouched, since it
    is not a string.
    """
    rows = _rows([['=HYPERLINK("http://x")', "-7", -7, "@cmd", "+1", "ok"]])
    chunks = [chunk async for chunk in stream_csv(["A"] * 6, rows)]
    line = b"".join(chunks).decode("utf-8-sig").splitlines()[1]
    cells = next(csv.reader([line]))

    assert cells[0].startswith("'=")
    assert cells[1] == "'-7"
    assert cells[2] == "-7"
    assert cells[3] == "'@cmd"
    assert cells[4] == "'+1"
    assert cells[5] == "ok"


@pytest.mark.asyncio
async def test_csv_trailer_parses_as_a_row():
    """The trailer must not break a strict reader.

    These files are read by reconciliation scripts, and CSV has no comment
    syntax: a one-field last line under a twelve-field header is a parse
    error, not a comment.
    """
    chunks = [
        chunk
        async for chunk in stream_csv(
            ["A", "B", "C"], _rows([[1, 2, 3]]), trailer="rows=1 scope=all"
        )
    ]
    parsed = list(csv.reader(io.StringIO(b"".join(chunks).decode("utf-8-sig"))))

    assert {len(row) for row in parsed} == {3}
    assert parsed[-1][0] == "# rows=1 scope=all"


@pytest.mark.asyncio
async def test_take_rows_leaves_the_shared_source_open():
    """Parts of a split export share one row stream, so a part must not close
    it — only the owner of the stream does, once every part is written."""
    closed = False

    async def source():
        nonlocal closed
        try:
            for index in range(10):
                yield [index]
        finally:
            closed = True

    rows = source()
    first = [row async for row in take_rows(rows, 4)]
    second = [row async for row in take_rows(rows, 4)]

    assert first == [[0], [1], [2], [3]]
    # Consecutive slices off one cursor, not a re-read.
    assert second == [[4], [5], [6], [7]]
    assert not closed
    await rows.aclose()
    assert closed


@pytest.mark.asyncio
async def test_stream_zip_closes_its_members_when_the_client_walks_away():
    """An abandoned download must not strand the cursor feeding it.

    Starlette stops draining the body on disconnect; if the archive generator
    then leaves its member source suspended, the server-side cursor behind it
    stays open until the event loop gets around to finalizing an abandoned
    generator.
    """
    closed = False

    async def payload():
        yield b"x" * 100
        yield b"y" * 100

    async def members():
        nonlocal closed
        try:
            yield ("one.csv", payload())
            yield ("two.csv", payload())
        finally:
            closed = True

    archive = stream_zip(members())
    await archive.__anext__()
    await archive.aclose()

    assert closed


@pytest.mark.asyncio
async def test_workbook_is_assembled_off_the_event_loop():
    """Row writing and ``close()`` run off the event loop on worker threads."""
    calls = []
    real_to_thread = asyncio.to_thread

    async def spy(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    with patch.object(tabular_export.asyncio, "to_thread", spy):
        payload = await build_xlsx([("Sheet", ["A"], _rows([[1], [2]]))])

    assert "write_rows" in calls
    assert "close" in calls
    assert zipfile.ZipFile(io.BytesIO(payload)).testzip() is None


@pytest.mark.asyncio
async def test_stream_csv_encodes_batches_off_the_event_loop():
    """CSV row formatting runs in bounded batches off the event loop."""
    calls = []
    real_to_thread = asyncio.to_thread

    async def spy(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    row_count = tabular_export._CSV_BATCH_ROWS + 5
    source = _rows([[i, f"val-{i}"] for i in range(row_count)])
    with patch.object(tabular_export.asyncio, "to_thread", spy):
        chunks = [
            chunk
            async for chunk in stream_csv(
                ["ID", "Value"], source, trailer=f"rows={row_count}"
            )
        ]

    assert calls.count("_encode_csv_rows") == 2
    lines = b"".join(chunks).decode("utf-8-sig").splitlines()
    assert lines[0] == "ID,Value"
    assert lines[1] == "0,val-0"
    assert lines[-2] == f"{row_count - 1},val-{row_count - 1}"
    assert lines[-1] == f"# rows={row_count},"


@pytest.mark.asyncio
async def test_stream_zip_compresses_off_the_event_loop_and_yields_to_other_tasks():
    """Deflate work runs on worker threads so concurrent coroutines stay scheduled."""
    calls = []
    real_to_thread = asyncio.to_thread

    async def spy(func, *args, **kwargs):
        calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    async def member_chunks():
        line = b"a" * 512 + b"\n"
        for _ in range(400):
            yield line

    ticks = 0
    stop = False

    async def ticker():
        nonlocal ticks
        while not stop:
            ticks += 1
            await asyncio.sleep(0)

    ticker_task = asyncio.create_task(ticker())
    try:
        with patch.object(tabular_export.asyncio, "to_thread", spy):
            payload = b"".join(
                [
                    chunk
                    async for chunk in stream_zip(
                        [("one.csv", member_chunks()), ("two.csv", member_chunks())]
                    )
                ]
            )
    finally:
        stop = True
        await ticker_task

    assert "write_member" in calls
    assert "close_member" in calls
    assert "close_archive" in calls
    assert ticks >= 4
    archive = zipfile.ZipFile(io.BytesIO(payload))
    assert archive.testzip() is None
    assert archive.namelist() == ["one.csv", "two.csv"]


@pytest.mark.asyncio
async def test_stream_zip_closes_cleanly_when_cancelled_mid_write():
    """Cancelling while a worker holds the zip lock keeps the loop responsive."""
    worker_entered = threading.Event()
    allow_worker_exit = threading.Event()
    closed_member_source = False
    real_write_member = tabular_export._ZipWriter.write_member

    def blocking_write_member(self, data: bytes) -> bytes:
        with self._lock:
            worker_entered.set()
            allow_worker_exit.wait(timeout=5)
        return real_write_member(self, data)

    async def chunks():
        nonlocal closed_member_source
        try:
            yield b"x" * tabular_export._ZIP_WRITE_CHUNK_BYTES
            yield b"y" * tabular_export._ZIP_WRITE_CHUNK_BYTES
        finally:
            closed_member_source = True

    async def consume():
        async for _ in stream_zip([("part.csv", chunks())]):
            pass

    with patch.object(tabular_export._ZipWriter, "write_member", blocking_write_member):
        task = asyncio.create_task(consume())
        while not worker_entered.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        # Let cancellation enter finally; the loop must keep ticking while
        # cleanup waits off-thread for the in-flight worker to release the lock.
        ticks = 0
        for _ in range(5):
            ticks += 1
            await asyncio.sleep(0.005)
        allow_worker_exit.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert ticks == 5
    assert closed_member_source


def test_zip_writer_ignores_late_calls_after_close():
    """Late worker calls after teardown return empty bytes instead of failing."""
    writer = tabular_export._ZipWriter()
    writer.open_member("part.csv")
    writer.close_member()
    assert writer.write_member(b"late") == b""
    writer.close_archive()
    assert writer.open_member("late.csv") == b""
    assert writer.write_member(b"late") == b""


@pytest.mark.asyncio
async def test_build_xlsx_closes_cleanly_when_cancelled_mid_write():
    """Cancelling while a worker holds the workbook lock keeps the loop responsive."""
    worker_entered = threading.Event()
    allow_worker_exit = threading.Event()
    real_write_rows = tabular_export._WorkbookWriter.write_rows
    captured_writer = []

    def blocking_write_rows(self, worksheet, start_row, rows, date_fmt, dt_fmt):
        captured_writer.append(self)
        with self._lock:
            worker_entered.set()
            allow_worker_exit.wait(timeout=5)
        return real_write_rows(self, worksheet, start_row, rows, date_fmt, dt_fmt)

    row_count = tabular_export._XLSX_BATCH_ROWS + 2

    async def source():
        for i in range(row_count):
            yield [i]

    with patch.object(
        tabular_export._WorkbookWriter, "write_rows", blocking_write_rows
    ):
        task = asyncio.create_task(build_xlsx([("Sheet", ["N"], source())]))
        while not worker_entered.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        ticks = 0
        for _ in range(5):
            ticks += 1
            await asyncio.sleep(0.005)
        allow_worker_exit.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert ticks == 5
    # A late-starting batch write after close is a safe no-op.
    assert real_write_rows(captured_writer[0], None, 1, [[99]], None, None) == 1


@pytest.mark.asyncio
async def test_sheet_name_truncation_strips_exposed_trailing_apostrophe():
    payload = await build_xlsx(
        [
            ("a" * 30 + "'s Usage", ["A"], _rows([["x"]])),
            ("'" + "a" * 30 + "'b", ["A"], _rows([["y"]])),
        ]
    )

    names = _workbook_names(payload)
    assert names == ["a" * 30, "a" * 29 + "_2"]


@pytest.mark.asyncio
async def test_sheet_names_with_supplementary_unicode_respect_utf16_limit():
    emoji_name = "📊 " + "a" * 30
    dup_emoji = "📊 " + "a" * 28
    payload = await build_xlsx(
        [
            (emoji_name, ["A"], _rows([["x"]])),
            (dup_emoji, ["A"], _rows([["y"]])),
            (dup_emoji, ["A"], _rows([["z"]])),
        ]
    )

    names = _workbook_names(payload)
    assert len(names) == 3 and len(set(names)) == 3
    assert all(len(name.encode("utf-16-le")) // 2 <= 31 for name in names)


@pytest.mark.asyncio
async def test_sheet_name_control_characters_do_not_corrupt_workbook_xml():
    import xml.etree.ElementTree as ET

    payload = await build_xlsx([("GPU\x00Usage\x1fTab", ["A"], _rows([["x"]]))])
    xml_bytes = zipfile.ZipFile(io.BytesIO(payload)).read("xl/workbook.xml")
    root = ET.fromstring(xml_bytes)
    titles = [el.attrib["name"] for el in root.iter() if el.tag.endswith("sheet")]
    assert titles == ["GPU_Usage_Tab"]


@pytest.mark.asyncio
async def test_build_xlsx_closes_row_stream_on_early_sheet_setup_error():
    closed = False

    async def source():
        nonlocal closed
        try:
            yield ["row1"]
            yield ["row2"]
        finally:
            closed = True

    with pytest.raises(TypeError):
        await build_xlsx([("Sheet", [None], source())])

    assert closed is True
