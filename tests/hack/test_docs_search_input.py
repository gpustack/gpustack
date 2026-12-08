"""Run search when the query changes through paste or IME composition."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest


def test_material_bundle_reads_search_query_on_keyup():
    import material

    bundles = list(
        (
            Path(material.__file__).resolve().parent / "templates/assets/javascripts"
        ).glob("bundle.*.min.js")
    )
    assert len(bundles) == 1
    bundle = bundles[0].read_text(encoding="utf-8")

    # Follow Material's wiring from the search-query element to its keyup listener.
    mount_match = re.search(
        r'(?P<input>[\w$]+)=[\w$]+\("search-query",[\w$]+\)'
        r".{0,1200}?"
        r"(?P<mount>[\w$]+)\((?P=input),\{worker\$:[\w$]+\}\)",
        bundle,
    )
    assert mount_match is not None

    watch_match = re.search(
        rf"function {re.escape(mount_match['mount'])}"
        r"\((?P<el>[\w$]+),\{worker\$:(?P<worker>[\w$]+)\}\)"
        r".{0,500}?"
        r"(?P<watch>[\w$]+)\((?P=el),\{worker\$:(?P=worker)\}\)",
        bundle,
    )
    assert watch_match is not None

    keyup_match = re.search(
        rf"function {re.escape(watch_match['watch'])}"
        r"\((?P<el>[\w$]+),\{worker\$:[\w$]+\}\)"
        r".{0,400}?"
        r'[\w$]+\((?P=el),"keyup"\)'
        r".{0,100}?"
        r"\(\)=>(?P=el)\.value",
        bundle,
    )
    assert keyup_match is not None


def test_search_input_notifies_material_of_committed_text():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the search input handler")
    root = Path(__file__).resolve().parents[2]
    script = """
const assert = require('node:assert/strict');
const listeners = new Map();
globalThis.document = {
  addEventListener: (type, listener) => listeners.set(type, listener)
};
require('./docs/javascripts/search-input.js');

const queries = [];
const target = new EventTarget();
target.matches = selector => selector === '[data-md-component="search-query"]';
target.addEventListener('keyup', () => queries.push(target.value));

target.value = 'ji';
listeners.get('input')({target, isComposing: true});
assert.deepEqual(queries, []);

target.value = '集群';
listeners.get('compositionend')({target});
assert.deepEqual(queries, ['集群']);

target.value = '集群管理';
listeners.get('input')({target, isComposing: false});
assert.deepEqual(queries, ['集群', '集群管理']);

listeners.get('input')({target: {matches: () => false}});
listeners.get('input')({target: new EventTarget()});
listeners.get('input')({target: null});
assert.deepEqual(queries, ['集群', '集群管理']);
"""
    subprocess.run([node, "-e", script], cwd=root, check=True, timeout=15)
