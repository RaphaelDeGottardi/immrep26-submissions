from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parent / "work"
TODO_CSV, NPZ = WORK / "sceptr_todo.csv", WORK / "sceptr_vectors.npz"
FIELDS = ["TRAV", "CDR3A", "TRBV", "CDR3B"]


def main() -> int:
    import sceptr

    if not TODO_CSV.exists():
        raise SystemExit(f"{TODO_CSV} not found -- run first:\n"
                         "  uv run python 02_build_features.py --plan")
    todo = pd.read_csv(TODO_CSV, keep_default_na=False)
    if not len(todo):
        print("nothing to embed; the cache is current.")
        return 0

    frame = todo[FIELDS].replace("", None)
    sceptr.disable_hardware_acceleration()
    print(f"embedding {len(frame)} receptors ...", flush=True)
    vectors = sceptr.calc_vector_representations(frame)

    keys = todo["key"].to_numpy(dtype=str)
    if NPZ.exists():
        z = np.load(NPZ)
        fresh = ~np.isin(keys, z["keys"])
        keys = np.concatenate([z["keys"], keys[fresh]])
        vectors = np.concatenate([z["vectors"], vectors[fresh]])
    NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, keys=keys.astype(str),
                        vectors=np.asarray(vectors, dtype=np.float32))
    print(f"wrote {NPZ} -- {len(keys)} receptors x {vectors.shape[1]} dimensions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
