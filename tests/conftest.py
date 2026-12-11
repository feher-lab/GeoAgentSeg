import pytest

import agentic_seg      # noqa: F401  (makes sinus_vlm importable from the repository root)


@pytest.fixture(autouse=True)
def isolated_project_folders(tmp_path, monkeypatch):
    """Tests never write operation records or read models from the real project folder."""
    from sinus_vlm import config, engine, exports, oplog
    # Existing pipeline tests exercise the boundary agents; the on-demand default has its own tests.
    monkeypatch.setattr(engine, 'REFINEMENT_POLICY', 'always')
    monkeypatch.setattr(exports, 'ROOT', tmp_path / 'exports')
    monkeypatch.setattr(oplog, 'ROOT', tmp_path / 'operation_records')
    monkeypatch.setattr(config, 'MODELS_DIR', tmp_path)
