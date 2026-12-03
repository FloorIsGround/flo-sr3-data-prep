"""Local text readers and caller-supplied overlap filtering."""

import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass

WORDS = re.compile(r"\w+", re.UNICODE)
WORD_WINDOW = 8


def digest(stream):
    sha = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        sha.update(block)
    return sha.hexdigest()


@dataclass(frozen=True)
class Document:
    text: str
    data: bytes
    location: str


def texts(path, stream, text_field):
    if path.suffix == ".txt":
        yield str(path), stream.read().decode("utf-8")
    elif path.suffix == ".jsonl":
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path}:{line_no}"
            try:
                row = json.loads(line.decode("utf-8"))
            except ValueError as exc:
                raise ValueError(f"{location}: invalid UTF-8 JSON") from exc
            if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
                raise TypeError(f"{location}: expected a string field {text_field!r}")
            yield location, row[text_field]
    elif path.suffix == ".parquet":
        try:
            from pyarrow.parquet import ParquetFile
        except ImportError as exc:
            raise ValueError("Install the parquet extra to read Parquet") from exc
        parquet = ParquetFile(stream)
        if parquet.schema_arrow.names.count(text_field) != 1:
            raise ValueError(f"{path}: expected one column {text_field!r}")
        row_no = 0
        for batch in parquet.iter_batches(
            batch_size=128, columns=[text_field], use_threads=False
        ):
            for value in batch.column(0).to_pylist():
                row_no += 1
                location = f"{path}:row {row_no}"
                if not isinstance(value, str):
                    raise TypeError(f"{location}: expected a string in {text_field!r}")
                yield location, value
    else:
        raise ValueError(f"Unsupported input suffix: {path.suffix}")


def documents(paths, text_field, sources):
    for path in paths:
        with path.open("rb") as stream:
            sha256 = digest(stream)
            stream.seek(0)
            for location, text in texts(path, stream, text_field):
                try:
                    data = text.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise ValueError(f"{location}: invalid UTF-8 text") from exc
                yield Document(text, data, location)
            stream.seek(0)
            if digest(stream) != sha256:
                raise ValueError(f"{path}: input changed while being read")
        sources.append({"name": path.name, "sha256": sha256})


class DocumentFilter:
    def __init__(self, db: sqlite3.Connection, deduplicate):
        self.db = db
        self.deduplicate = deduplicate
        self.has_holdout = False
        db.execute("CREATE TABLE holdout (hash BLOB PRIMARY KEY) WITHOUT ROWID")
        db.execute("CREATE TABLE seen (hash BLOB PRIMARY KEY) WITHOUT ROWID")

    @staticmethod
    def keys(document):
        words = WORDS.findall(document.text.casefold())
        content = " ".join(words).encode("utf-8") if words else document.data
        exact = hashlib.sha256(b"document\0" + content).digest()
        windows = (
            hashlib.sha256(
                b"window\0" + " ".join(words[i : i + WORD_WINDOW]).encode()
            ).digest()
            for i in range(len(words) - WORD_WINDOW + 1)
        )
        return exact, windows

    def add_holdout(self, document):
        if document.data:
            self.has_holdout = True
            exact, windows = self.keys(document)
            self.db.execute("INSERT OR IGNORE INTO holdout VALUES (?)", (exact,))
            self.db.executemany(
                "INSERT OR IGNORE INTO holdout VALUES (?)", ((key,) for key in windows)
            )

    def rejection(self, document, *, protect):
        if not document.data:
            return "empty"
        if (not protect or not self.has_holdout) and not self.deduplicate:
            return None
        exact, windows = self.keys(document)
        if (
            protect
            and self.has_holdout
            and (self._overlap(exact) or any(self._overlap(key) for key in windows))
        ):
            return "holdout_overlap"
        if (
            self.deduplicate
            and not self.db.execute(
                "INSERT OR IGNORE INTO seen VALUES (?)", (exact,)
            ).rowcount
        ):
            return "duplicate"
        return None

    def _overlap(self, key):
        return self.db.execute(
            "SELECT 1 FROM holdout WHERE hash = ?", (key,)
        ).fetchone()
