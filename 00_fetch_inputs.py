from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from immrep26 import config


SUPPLIED = (config.COMPETITION_CSV, config.LABELS_CSV)


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def fetch_iggytop() -> None:
    target = config.IGGYTOP_H5AD
    if target.exists() and sha256(target) == config.IGGYTOP_SHA256:
        print(f"IgGyTop {config.IGGYTOP_RELEASE}: already present and verified")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading IgGyTop {config.IGGYTOP_RELEASE} (~48 MB) ...", flush=True)
    tmp = target.with_suffix(".part")
    req = urllib.request.Request(config.IGGYTOP_URL,
                                 headers={"User-Agent": "immrep26-submissions"})
    with urllib.request.urlopen(req) as r, tmp.open("wb") as fh:
        while block := r.read(1 << 20):
            fh.write(block)
    got = sha256(tmp)
    if got != config.IGGYTOP_SHA256:
        tmp.unlink()
        raise SystemExit(f"SHA256 mismatch for {config.IGGYTOP_URL}\n"
                         f"  expected {config.IGGYTOP_SHA256}\n  got      {got}")
    tmp.rename(target)
    print(f"  verified -> {target}")


def _safe_extract(archive: Path, into: Path) -> list[str]:
    names = []
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            dest = (into / member).resolve()
            if not str(dest).startswith(str(into.resolve())):
                raise SystemExit(f"refusing unsafe path in {archive.name}: {member!r}")
            names.append(member)
        z.extractall(into)
    return names


def fetch_kaggle() -> bool:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception:
        return False
    try:
        api = KaggleApi()
        api.authenticate()
    except Exception as exc:
        print(f"  kaggle is installed but not authenticated ({exc.__class__.__name__})")
        return False
    print(f"downloading competition '{config.KAGGLE_COMPETITION}' from Kaggle ...",
          flush=True)
    try:
        api.competition_download_files(config.KAGGLE_COMPETITION,
                                       path=str(config.INPUTS_DIR), quiet=False)
    except Exception as exc:
        print(f"  Kaggle refused the download: {exc}")
        return False
    archive = config.INPUTS_DIR / f"{config.KAGGLE_COMPETITION}.zip"
    if archive.exists():
        print(f"  extracting {archive.name} ...")
        for name in _safe_extract(archive, config.INPUTS_DIR):
            print(f"    {name}")
        archive.unlink()
    return all(p.exists() for p in SUPPLIED)


def main() -> int:
    config.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    fetch_iggytop()

    if any(not p.exists() for p in SUPPLIED):
        fetch_kaggle()

    missing = [p for p in SUPPLIED if not p.exists()]
    if missing:
        print(f"\nmissing from {config.INPUTS_DIR}/:")
        for p in missing:
            print(f"  {p.name}")
        print(f"\nDownload from {config.KAGGLE_DATA_URL} (Kaggle account, "
              "competition rules accepted).\nOr, with an API token at "
              "~/.kaggle/kaggle.json:\n"
              "  uv run --with kaggle python 00_fetch_inputs.py")
        return 1
    print(f"\nall inputs present in {config.INPUTS_DIR}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
