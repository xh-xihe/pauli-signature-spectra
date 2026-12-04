"""Load numerical search inputs and save the effective configuration with the results."""
import json
from pathlib import Path
import re

from pauli_families import MODES


def load_config(path):
    c = json.loads(Path(path).read_text(encoding="utf8"))
    table = c["table"]
    if table not in {"I", "II", "III", "IV"}:
        raise ValueError(f"Unknown table in {path}")
    protocol = {"I":"torch-polar-unrestricted", "II":"torch-polar-cyclic-plus-one"}.get(table, "numqi-polar-sector-search")
    if c["protocol"] != protocol:
        raise ValueError(f"Unsupported search protocol for Table {table} in {path}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", str(c["row"])):
        raise ValueError(f"Invalid row identifier in {path}")
    words = c["paulis"]
    if not (1 <= c["k"] <= 2**c["n"] and words and len(words) == len(set(words))
            and all(len(w) == c["n"] and set(w) <= set("IXYZ") and set(w) != {"I"} for w in words)):
        raise ValueError(f"Invalid dimensions or Pauli tuple in {path}")
    if (len(set(c["modes"])) != len(c["modes"]) or not c["modes"]
            or not set(c["modes"]).issubset(MODES) or c["grid_points"] < 2 or c["kl_weight"] <= 0):
        raise ValueError(f"Invalid modes, grid or penalty in {path}")
    if table in ("I","II"):
        expected = ["unconstrained" if table == "I" else "cyclic_basis"]
        if c["modes"] != expected or (table == "II" and (c["n"],c["k"]) != (3,2)):
            raise ValueError(f"The example scanner does not support this configuration: {path}")
        if any(len(pair) != 2 or min(pair) < 1 for pair in c["stages"].values()):
            raise ValueError(f"Each search stage needs positive restart and iteration counts in {path}")
    elif (c["endpoint_restarts"] < 1 or c["endpoint_maxiter"] < 1
          or c["interior_retry_starts"] < 0 or min(c["validation"].values()) <= 0):
        raise ValueError(f"Invalid branch search budgets or tolerances in {path}")
    return c


def load_rows(table, selected=None):
    source = Path(__file__).resolve().parents[1]/"configs"/table
    rows = [load_config(p) for p in ([selected] if selected else sorted(source.glob("*.json")))]
    if not rows or any(c["table"] != table for c in rows):
        raise ValueError(f"No matching inputs for Table {table}")
    return rows


def save_config(c, path):
    path.write_text(json.dumps(c, indent=2, allow_nan=False)+"\n", encoding="utf8")
