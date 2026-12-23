import json

import pytest

from cap_harness.task_plugins import discover, main


def test_external_plugin_discovery_and_dispatch(tmp_path):
    plugin = tmp_path / "external"
    plugin.mkdir()
    (plugin / "aspire-plugin.json").write_text(json.dumps({
        "api_version": 1, "id": "test-external", "entry": "start.py",
    }))
    (plugin / "start.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "Path(sys.argv[1]).write_text(os.environ['ASPIRE_PLUGIN_ID'] + "
        "'|' + os.environ['ASPIRE_MEMORY_DIR'])\n"
    )
    receipt = tmp_path / "receipt"
    assert main(["--plugin-dir", str(tmp_path), "--memory-dir", str(tmp_path),
                 "run", "test-external", str(receipt)]) == 0
    assert receipt.read_text() == f"test-external|{tmp_path}"
    (plugin / "aspire-plugin.json").write_text(json.dumps({
        "api_version": 1, "id": "test-external", "entry": "../outside.py",
    }))
    (tmp_path / "outside.py").touch()
    with pytest.raises(ValueError, match="Invalid plugin entry"):
        discover([tmp_path])
