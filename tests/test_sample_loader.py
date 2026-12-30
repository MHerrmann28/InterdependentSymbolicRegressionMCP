"""Tests for utils/sample_loader.py: file formats and input validation."""
import json
import sys
import types

import numpy as np
import pytest

from tests.conftest import EXAMPLE_FILE
from utils.sample_loader import SampleLoader, validate_samples

SAMPLES = {"X0": [1, 2], "y0": [3, 4], "X1": [5], "y1": [6]}
EXPECTED = ([1.0, 2.0], [3.0, 4.0], [5.0], [6.0])


def _text(content: str):
    return lambda path: path.write_text(content, encoding="utf-8")


# Every supported layout, each holding the same samples as SAMPLES.
FORMATS = [
    pytest.param("s.json", _text(json.dumps(SAMPLES)), id="json-keys"),
    pytest.param("s.json", _text(json.dumps({"points_ind": [[1, 2], [3, 4]], "points_dep": [[5], [6]]})),
                 id="json-api-layout"),
    pytest.param("s.json", _text("[[1, 2], [3, 4], [5], [6]]"), id="json-list-of-4"),
    pytest.param("s.jsonl", _text('{"X0": [1, 2], "y0": [3, 4]}\n{"X1": [5], "y1": [6]}\n'), id="jsonl-objects"),
    pytest.param("s.ndjson", _text("[1, 2]\n[3, 4]\n[5]\n[6]\n"), id="ndjson-lists"),
    pytest.param("s.npz", lambda path: np.savez(path, **SAMPLES), id="npz"),
    pytest.param("s.csv", _text("X0,y0,X1,y1\n1,3,5,6\n2,4,,\n"), id="csv-padded"),
    pytest.param("s.tsv", _text("x_0\ty_0\tx_1\ty_1\n1\t3\t5\t6\n2\t4\t\t\n"), id="tsv-underscore-keys"),
    pytest.param("s.txt", _text("X_0 = [1, 2]\ny_0 = [3, 4]\nX_1: [5]\ny_1: [6]\n"), id="txt-assignments"),
    pytest.param("s.txt", _text("# comment\n[1, 2]\n[3, 4]\n[5]\n[6]\n"), id="txt-one-list-per-line"),
]


@pytest.mark.parametrize("filename, write", FORMATS)
def test_supported_formats_load_the_same_samples(tmp_path, filename, write):
    path = tmp_path / filename
    write(path)
    assert SampleLoader(str(path)).load() == EXPECTED


def test_example_file_loads():
    X0, y0, X1, y1 = SampleLoader(str(EXAMPLE_FILE)).load()
    assert len(X0) == len(y0) == 20
    assert len(X1) == len(y1) == 20


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        SampleLoader(str(tmp_path / "nope.json")).load()


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "samples.xyz"
    path.write_text("[1]")
    with pytest.raises(NotImplementedError, match=r"\.xyz"):
        SampleLoader(str(path)).load()


def test_npz_with_pickled_objects_is_rejected(tmp_path):
    # Loading a pickle can run arbitrary code, so .npz files must not be unpickled.
    path = tmp_path / "evil.npz"
    obj = np.array([{"a": 1}], dtype=object)
    np.savez(path, X0=obj, y0=obj, X1=obj, y1=obj)
    with pytest.raises(ValueError, match="allow_pickle"):
        SampleLoader(str(path)).load()


def test_npy_with_pickled_objects_is_rejected(tmp_path):
    # Same reason as for .npz: a pickled .npy file (e.g. a saved dict) could run code on load.
    path = tmp_path / "evil.npy"
    np.save(path, SAMPLES, allow_pickle=True)
    with pytest.raises(ValueError, match="pickle"):
        SampleLoader(str(path)).load()


def test_npy_numeric_array_loads(tmp_path):
    # Without pickle, .npy holds one plain array: 4 rows X0, y0, X1, y1 of equal length.
    path = tmp_path / "s.npy"
    np.save(path, np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=float))
    assert SampleLoader(str(path)).load() == ([1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0])


def test_torch_files_are_loaded_without_unpickling(tmp_path, monkeypatch):
    # torch.load with weights_only=False unpickles arbitrary objects. PyTorch is not a dependency,
    # so a stand-in module records how the loader calls it.
    calls = []

    def fake_load(path, **kwargs):
        calls.append(kwargs)
        return {"X0": [1, 2], "y0": [3, 4], "X1": [5], "y1": [6]}

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(load=fake_load, Tensor=type("Tensor", (), {})))
    path = tmp_path / "s.pt"
    path.write_bytes(b"")

    assert SampleLoader(str(path)).load() == EXPECTED
    assert calls == [{"map_location": "cpu", "weights_only": True}]


def test_csv_missing_column_raises(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("X0,y0,X1\n1,2,3\n")
    with pytest.raises(ValueError, match="missing columns"):
        SampleLoader(str(path)).load()


def test_csv_incomplete_row_raises(tmp_path):
    path = tmp_path / "s.csv"
    path.write_text("X0,y0,X1,y1\n1,2,3,\n")   # X1 has a value but y1 does not
    with pytest.raises(ValueError, match="Incomplete rows"):
        SampleLoader(str(path)).load()


@pytest.mark.parametrize("X0, y0, message", [
    pytest.param([1, 2], [1], "does not match", id="length-mismatch"),
    pytest.param([], [], "is empty", id="empty"),
    pytest.param([float("nan")], [1], "NaN or infinite", id="nan"),
    pytest.param([float("inf")], [1], "NaN or infinite", id="inf"),
    pytest.param([[1, 2], [3, 4]], [1, 2], "one-dimensional", id="multi-feature"),
    pytest.param(["a"], [1], "only numbers", id="non-numeric"),
])
def test_validate_samples_rejects_invalid_input(X0, y0, message):
    with pytest.raises(ValueError, match=message):
        validate_samples(X0, y0, [1], [1])


def test_validate_samples_flattens_column_vectors():
    assert validate_samples([[1], [2]], [[3, 4]], [5], [6]) == EXPECTED
