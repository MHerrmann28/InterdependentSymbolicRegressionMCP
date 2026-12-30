"""Load symbolic-regression samples (X0, y0, X1, y1) from various file formats.

The ISR API (POST /v1/fits) expects two datasets, each as a pair of flat lists [x, y]:

    {
      "points_ind": [[1, 2, 3], [1, 2, 3]],        # [X0, y0]  independent function
      "points_dep": [[0.5, 1, 1.5], [1.6, 3.3, 4.9]]  # [X1, y1]  dependent function
    }

So every sample has exactly one input feature. X0/y0 must have equal length, as must
X1/y1; the two datasets may differ in length. All values must be finite numbers.

Supported layouts per format
----------------------------
Every format accepts either the X0/y0/X1/y1 keys or the API layout
points_ind = [X0, y0], points_dep = [X1, y1].

.json           Object with keys X0, y0, X1, y1, or points_ind/points_dep (i.e. the
                API request body itself), or a list of 4 lists in the order X0, y0, X1, y1.
.jsonl/.ndjson  Either one object per line (all objects merged, e.g. {"X0": [...]}),
                or 4 lines each holding one list in the order X0, y0, X1, y1.
.npz            Archive with the arrays stored under the keys above.
.npy            A plain numeric array with 4 rows in the order X0, y0, X1, y1 (so both
                datasets have the same length). Pickled objects are refused.
.pt/.pth/.bin   torch.save'd dict with the keys above, or a tuple/list of 4 tensors/lists
                (loaded with weights_only=True, so no arbitrary objects).
.csv/.tsv       Four columns X0, y0, X1, y1. Since the two datasets can differ in length,
                the shorter pair is padded with empty cells, which are dropped on load.
.txt            Either named assignments ("X0 = [...]", "points_ind: [[...], [...]]",
                may span lines), a single literal holding one of the layouts above,
                or 4 Python/JSON list literals, one per line, in the order X0, y0, X1, y1.

Key names are matched case-insensitively and with underscores ignored, so
X0, X_0, x0 and x_0 are all accepted (likewise points_ind / pointsInd).

Arrays shaped (n, 1) or (1, n) are flattened; anything with more than one feature
is rejected.
"""
from pathlib import Path
import ast
import json
import re

import numpy as np
import pandas as pd


EXTENSION_MAP = {
    ".npy": "npy",
    ".npz": "npz",
    ".pt": "torch",
    ".pth": "torch",
    ".bin": "torch",
    ".json": "json",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".csv": "csv",
    ".tsv": "csv",
    ".txt": "txt",
}

KEYS = ("x0", "y0", "x1", "y1")
API_KEYS = ("pointsind", "pointsdep")

# (X0, y0, X1, y1) as plain Python lists, ready to be sent as JSON.
Samples = tuple[list[float], list[float], list[float], list[float]]


def _normalize_key(key: str) -> str:
    return str(key).replace("_", "").strip().lower()


def to_flat_list(name: str, value, source: str = "input") -> list[float]:
    """Convert value to a flat list of finite floats, or raise ValueError."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} in {source} must contain only numbers") from e

    # Accept column/row vectors (n, 1) / (1, n); reject multi-feature data.
    if arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(
            f"{name} in {source} must be one-dimensional (single feature), "
            f"got shape {arr.shape}"
        )
    if arr.size == 0:
        raise ValueError(f"{name} in {source} is empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} in {source} contains NaN or infinite values")

    return [float(v) for v in arr]


def validate_samples(X0, y0, X1, y1, source: str = "input") -> Samples:
    """Validate (X0, y0, X1, y1) and return them as lists of floats, or raise ValueError."""
    X0, y0, X1, y1 = (
        to_flat_list(name, v, source) for name, v in zip(("X0", "y0", "X1", "y1"), (X0, y0, X1, y1))
    )
    for name, X, y in (("0", X0, y0), ("1", X1, y1)):
        if len(X) != len(y):
            raise ValueError(f"len(X{name})={len(X)} does not match len(y{name})={len(y)} in {source}")
    return X0, y0, X1, y1


class SampleLoader:
    def __init__(self, path: str):
        self.path = Path(path)

    def load(self) -> Samples:
        if not self.path.is_file():
            raise FileNotFoundError(f"Sample file not found: {self.path}")

        file_type = EXTENSION_MAP.get(self.path.suffix.lower())
        loaders = {
            "npy": self._load_npy_file,
            "npz": self._load_npz_file,
            "json": self._load_json_file,
            "jsonl": self._load_jsonl_file,
            "csv": self._load_csv_file,
            "txt": self._load_txt_file,
            "torch": self._load_tensor_file,
        }
        if file_type not in loaders:
            raise NotImplementedError(
                f"Unsupported file type '{self.path.suffix}'. "
                f"Supported: {', '.join(sorted(EXTENSION_MAP))}"
            )
        return self._finalize(loaders[file_type]())

    # ------------------------------------------------------------------ loaders

    def _load_npy_file(self):
        # Never unpickle: a pickled .npy file could run arbitrary code when loaded.
        try:
            return np.load(self.path, allow_pickle=False)
        except ValueError as e:
            raise ValueError(
                ".npy files must hold a plain numeric array (4 rows X0, y0, X1, y1); pickled "
                "objects such as dicts are not loaded for security reasons. Use .npz or .json instead."
            ) from e

    def _load_npz_file(self):
        with np.load(self.path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def _load_json_file(self):
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def _load_jsonl_file(self):
        with open(self.path, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f if line.strip()]
        if entries and all(isinstance(e, dict) for e in entries):
            merged = {}
            for e in entries:
                merged.update(e)
            return merged
        return entries

    def _load_tensor_file(self):
        try:
            import torch
        except ImportError as e:
            raise ImportError("PyTorch is required to load .pt/.pth/.bin files") from e
        # weights_only=True: tensors and plain containers only, no arbitrary pickled objects.
        data = torch.load(self.path, map_location="cpu", weights_only=True)

        def to_numpy(v):
            return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v

        if isinstance(data, dict):
            return {k: to_numpy(v) for k, v in data.items()}
        if isinstance(data, (list, tuple)):
            return [to_numpy(v) for v in data]
        return to_numpy(data)

    def _load_csv_file(self):
        sep = "\t" if self.path.suffix.lower() == ".tsv" else None
        df = pd.read_csv(self.path, sep=sep, engine="python")

        columns = {_normalize_key(c): c for c in df.columns}
        missing = [k for k in KEYS if k not in columns]
        if missing:
            raise ValueError(
                f"CSV is missing columns for {missing}. Found columns: {list(df.columns)}"
            )

        result = {}
        for x_key, y_key in (("x0", "y0"), ("x1", "y1")):
            pair = df[[columns[x_key], columns[y_key]]].dropna(how="all")
            if pair.isna().any().any():
                raise ValueError(
                    f"Incomplete rows in columns {list(pair.columns)} of {self.path}"
                )
            result[x_key] = pair.iloc[:, 0].to_numpy(dtype=float)
            result[y_key] = pair.iloc[:, 1].to_numpy(dtype=float)
        return result

    def _load_txt_file(self):
        text = self.path.read_text(encoding="utf-8")

        # Variant 1: named assignments, e.g. "X0 = [1, 2, 3]" or "points_ind: [[..], [..]]".
        pattern = re.compile(r"^\s*([A-Za-z][A-Za-z_]*\d?)\s*[=:]\s*", re.MULTILINE)
        matches = list(pattern.finditer(text))
        if matches:
            result = {}
            for i, m in enumerate(matches):
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                result[m.group(1)] = self._parse_literal(text[m.end():end])
            return result

        # Variant 2: the whole file is one literal, e.g. "([...], [...], [...], [...])".
        try:
            return self._parse_literal(text)
        except ValueError:
            pass

        # Variant 3: one list literal per non-empty line.
        lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        return [self._parse_literal(ln) for ln in lines]

    # ------------------------------------------------------------------ helpers

    def _parse_literal(self, s: str):
        s = s.strip().rstrip(",;").strip()
        try:
            return ast.literal_eval(s)
        except (ValueError, SyntaxError):
            try:
                return json.loads(s)
            except json.JSONDecodeError as e:
                raise ValueError(f"Could not parse list in {self.path}: {s[:80]!r}") from e

    def _extract_values(self, data) -> list:
        """Return the raw (X0, y0, X1, y1) entries from a dict or a 4-element sequence."""
        if isinstance(data, dict):
            normalized = {_normalize_key(k): v for k, v in data.items()}

            # API layout: points_ind = [X0, y0], points_dep = [X1, y1].
            if all(k in normalized for k in API_KEYS):
                values = []
                for key in API_KEYS:
                    pair = normalized[key]
                    if not isinstance(pair, (list, tuple, np.ndarray)) or len(pair) != 2:
                        raise ValueError(f"{self.path}: '{key}' must be a pair [x, y]")
                    values.extend(pair)
                return values

            missing = [k for k in KEYS if k not in normalized]
            if missing:
                raise ValueError(
                    f"{self.path} is missing {missing}. Found keys: {list(data.keys())}. "
                    f"Expected X0, y0, X1, y1 or points_ind, points_dep."
                )
            return [normalized[k] for k in KEYS]

        if isinstance(data, (list, tuple, np.ndarray)) and len(data) == 4:
            return list(data)

        raise ValueError(
            f"{self.path} must contain X0, y0, X1, y1 or points_ind, points_dep "
            f"(as named entries or 4 sequences in the order X0, y0, X1, y1)"
        )

    def _finalize(self, data) -> Samples:
        """Turn the loaded data into validated (X0, y0, X1, y1) lists of floats."""
        return validate_samples(*self._extract_values(data), source=str(self.path))
