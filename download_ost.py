import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


RECORD = "https://zenodo.org/records/17362783/files"
SHA256 = {
    "train.parquet": "61d665aadb709f95771e536cd05bae0e7b580891930d962e44062fb3b7bdc898",
    "test.parquet": "38faa7fcc611cbc7fb542513f07af636eda33f4e0ff8b693df2e62fd5b791a63",
}


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = directory / name
        if path.exists() and checksum(path) == expected:
            print(f"Verified {path}")
            continue
        with NamedTemporaryFile(dir=directory, delete=False) as stream:
            partial = Path(stream.name)
        try:
            with urlopen(f"{RECORD}/{name}?download=1", timeout=90) as source:
                with partial.open("wb") as target:
                    copyfileobj(source, target)
            if checksum(partial) != expected:
                raise ValueError(f"SHA-256 mismatch for {name}")
            partial.replace(path)
            print(f"Downloaded and verified {path}")
        finally:
            partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download the two OST challenge splits from their versioned Zenodo record.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/ost"))
    download(parser.parse_args().data_dir)
