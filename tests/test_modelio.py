import pytest

from ortik import modelio


def test_version_lifecycle_and_rollback(tmp_path):
    root = tmp_path / "models"
    assert modelio.get_current(root) is None
    assert modelio.list_versions(root) == []

    modelio.register_version(root, "v0.1", "base-a", {"train_loss": 2.0})
    modelio.register_version(root, "v0.2", "base-a", {"train_loss": 1.5})
    assert [v["name"] for v in modelio.list_versions(root)] == ["v0.1", "v0.2"]

    modelio.set_current(root, "v0.2")
    assert modelio.get_current(root) == "v0.2"
    assert modelio.resolve_version(root, "current").name == "v0.2"

    previous = modelio.rollback(root)
    assert previous == "v0.1"
    assert modelio.get_current(root) == "v0.1"

    with pytest.raises(ValueError):
        modelio.rollback(root)


def test_set_current_rejects_unknown_version(tmp_path):
    root = tmp_path / "models"
    with pytest.raises(FileNotFoundError):
        modelio.set_current(root, "nope")


def test_resolve_version_requires_a_selection(tmp_path):
    root = tmp_path / "models"
    with pytest.raises(ValueError):
        modelio.resolve_version(root, "current")
