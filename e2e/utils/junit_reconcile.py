"""Reconcile the JUnit report with the release selection and outcomes.

The release manifest records what pytest reported; the JUnit file records
what the report layer emitted. A disagreement between the two means a
result was lost or fabricated on the way to the report, so the comparison
is set-based on the full parametrized identities, not just counts: the
selection matrix deduplicates by base nodeid while real runs execute one
item per parametrization, so only the kept-item set is the truth to
reconcile against.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple


def junit_identity(nodeid: str) -> Tuple[str, str]:
    """The (classname, name) pair the JUnit plugin writes for a nodeid.

    ``path/to/test_x.py::Class::test_y[param]`` maps to
    ``("path.to.test_x.Class", "test_y[param]")`` — the deterministic
    forward construction of what pytest emits, used instead of guessing a
    nodeid back from a classname.
    """
    path, *tail = nodeid.split("::")
    name = tail[-1] if tail else path
    classes = tail[:-1]
    classname = path[: -len(".py")].replace("/", ".") if path.endswith(".py") else path
    if classes:
        classname = ".".join([classname, *classes])
    return classname, name


def _failed_identities(test_records: List[dict]) -> set:
    """Identities of tests any phase (setup/call/teardown) recorded failed."""
    failed = set()
    for record in test_records:
        if record.get("outcome") == "failed":
            failed.add(junit_identity(record["nodeid"]))
    return failed


def _read_junit_cases(junit_path) -> dict:
    """Map each JUnit testcase identity to its outcome.

    Raises FileNotFoundError / ParseError for a missing or unreadable
    report so the caller can turn either into a reconciliation problem.
    """
    root = ET.parse(junit_path).getroot()
    cases = {}
    for case in root.iter("testcase"):
        outcome = "passed"
        for child in case:
            if child.tag in ("failure", "error"):
                outcome = "failed"
                break
            if child.tag == "skipped":
                outcome = "skipped"
        identity = (case.get("classname") or "", case.get("name") or "")
        cases[identity] = outcome
    return cases


def reconcile_junit(
    junit_path, selected_nodeids: List[str], test_records: List[dict]
) -> Optional[str]:
    """Compare the JUnit report with the selection and recorded outcomes.

    Args:
        junit_path: JUnit XML path pytest was configured to write.
        selected_nodeids: Full parametrized nodeids of the final selection.
        test_records: Per-phase records as the release reporter stores them.

    Returns:
        None when the report agrees with the selection and outcomes, else a
        human-readable problem for the manifest's trust decision.
    """
    try:
        cases = _read_junit_cases(junit_path)
    except FileNotFoundError:
        return f"JUnit report is missing: {junit_path}"
    except ET.ParseError as exc:
        return f"JUnit report cannot be parsed: {exc}"

    expected = {junit_identity(nodeid) for nodeid in selected_nodeids}
    problems = []
    missing = expected - set(cases)
    if missing:
        problems.append(f"{len(missing)} selected test(s) missing from JUnit")
    extra = set(cases) - expected
    if extra:
        problems.append(f"{len(extra)} JUnit testcase(s) outside the selection")
    junit_failed = {
        identity for identity, outcome in cases.items() if outcome == "failed"
    }
    recorded_failed = _failed_identities(test_records)
    if junit_failed != recorded_failed:
        problems.append(
            f"failed set mismatch: JUnit {len(junit_failed)}, "
            f"manifest {len(recorded_failed)}"
        )
    return "; ".join(problems) or None


def junit_path_of(config) -> Optional[Path]:
    """The JUnit path configured for this run, None without --junitxml."""
    xmlpath = getattr(config.option, "xmlpath", None)
    return Path(xmlpath) if xmlpath else None
