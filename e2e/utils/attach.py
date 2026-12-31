"""Allure attachment helpers shared by every e2e test module."""

import json

import allure


def attach_json(data, name: str) -> None:
    """Attach a JSON payload to the Allure report.

    ensure_ascii=False keeps non-ASCII answer content (Chinese filler,
    markers, emoji) readable in the report instead of \\uXXXX escapes.
    """
    allure.attach(
        json.dumps(data, indent=2, default=str, ensure_ascii=False),
        name=name,
        attachment_type=allure.attachment_type.JSON,
    )


def attach_evidence(name: str, summary: list, data=None) -> None:
    """Attach a self-explaining evidence block to the Allure report.

    A bare JSON payload reads as counters only the test author can
    decode; the summary lines state what happened in this run and why it
    is the expected behavior, so a report reader can confirm the test
    process was healthy without the sources at hand. The raw payload is
    kept below the summary for the exact numbers.

    Args:
        name: Attachment title shown in the report.
        summary: Human-readable lines; lead with the outcome.
        data: Raw payload appended under a "Raw data" section.
    """
    text = "\n".join(summary)
    if data is not None:
        text += "\n\nRaw data:\n" + json.dumps(
            data, indent=2, default=str, ensure_ascii=False
        )
    allure.attach(text, name=name, attachment_type=allure.attachment_type.TEXT)
