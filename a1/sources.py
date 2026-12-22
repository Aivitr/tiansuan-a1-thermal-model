"""Read original artifacts at the recorded upstream revision."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def read_source(source, revision, data_dir, fetch=False):
    path = data_dir / Path(source["path"]).name
    cached = path.is_file()
    if cached:
        data = path.read_bytes()
    elif fetch:
        root = f"https://raw.githubusercontent.com/OPEN-TianSuan/MobiCom24-SatelliteCOTS/{revision}"
        with urlopen(f"{root}/{source['path']}", timeout=30) as response:
            data = response.read()
    else:
        raise FileNotFoundError(f"{path} (restore the fixed input or use --fetch)")

    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if not cached:
        data_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=data_dir, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(data)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    return data
