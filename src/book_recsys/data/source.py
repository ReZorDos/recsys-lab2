from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd

SOURCE = (
    "https://raw.githubusercontent.com/zygmuntz/goodbooks-10k/"
    "6dd165b555a7b47b2dd36743a425776e641ff50c"
)
CHECKSUMS = {
    "books.csv": "4d21d0e0433128657c752e3a3d0405ac0ec11675d6c70c64cb0abf4ab1acb76a",
    "ratings.csv": "1ee8a97172bd6d97147a30d9cfb3029ac240bd27ba2aa9365981c051c65113f8",
}
BOOK_FIELDS = ["book_id", "title", "authors", "language_code", "original_publication_year"]


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def ensure_file(data_dir: Path, name: str) -> Path:
    path = data_dir / name
    if path.is_file() and checksum(path) == CHECKSUMS[name]:
        return path

    data_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=data_dir, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            with temporary, urlopen(f"{SOURCE}/{name}", timeout=60) as response:
                copyfileobj(response, temporary)
            if checksum(temporary_path) != CHECKSUMS[name]:
                raise ValueError(f"Checksum mismatch for {name}")
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return path


def load_goodbooks(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    books = pd.read_csv(ensure_file(data_dir, "books.csv"), usecols=BOOK_FIELDS)
    ratings = pd.read_csv(
        ensure_file(data_dir, "ratings.csv"),
        dtype={"user_id": "int32", "book_id": "int32", "rating": "int8"},
    )
    if not books.book_id.is_unique or not ratings.book_id.isin(books.book_id).all():
        raise ValueError("Book identifiers do not match the catalog")
    if not ratings.rating.between(1, 5).all():
        raise ValueError("Expected ratings between 1 and 5")
    return books, ratings
