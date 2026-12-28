"""Generated API clients under gpustack/client/ stay in sync with gpustack/codegen/."""

import shutil
from pathlib import Path

from hack.check_codegen import CLIENT_DIR, check_codegen


def test_committed_generated_clients_match_codegen():
    errors = check_codegen()
    assert errors == [], "\n".join(errors)


def test_check_codegen_detects_hand_edit_and_orphan_file(tmp_path):
    client_copy = tmp_path / "client"
    shutil.copytree(CLIENT_DIR, client_copy)

    edited = client_copy / "generated_model_client.py"
    edited.write_text(
        edited.read_text(encoding="utf-8") + "\nHAND_EDITED_SENTINEL = True\n",
        encoding="utf-8",
    )
    orphan = client_copy / "generated_orphan_client.py"
    orphan.write_text("VALUE = 1\n", encoding="utf-8")

    errors = check_codegen(client_copy)
    joined = "\n".join(errors)
    assert "generated_model_client.py" in joined
    assert "generated_orphan_client.py" in joined
    assert Path(edited).exists()
