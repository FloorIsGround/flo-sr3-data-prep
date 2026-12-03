"""Write and verify the version 1 document-aligned shard format."""

import json
import sqlite3
import sys
from array import array
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .inputs import DocumentFilter, digest, documents

SCHEMA_VERSION = 1
TYPES = {"<u2": ("H", 2), "<u4": ("I", 4), "<u8": ("Q", 8)}
MAX_BATCH_BYTES = 8 << 20


def file_sha256(path):
    with path.open("rb") as stream:
        return digest(stream)


def write_values(stream, dtype, values):
    typecode, width = TYPES[dtype]
    data = array(typecode, values)
    if data.itemsize != width:
        raise ValueError(f"Platform has no {width}-byte array type for {dtype}")
    if sys.byteorder == "big":
        data.byteswap()
    data.tofile(stream)


def read_values(stream, dtype):
    typecode, width = TYPES[dtype]
    while block := stream.read(width * 32768):
        data = array(typecode)
        if data.itemsize != width or len(block) % width:
            raise ValueError(f"Invalid binary array for {dtype}")
        data.frombytes(block)
        if sys.byteorder == "big":
            data.byteswap()
        yield from data


class ShardWriter:
    def __init__(self, stack, directory, prefix, token_dtype):
        self.paths = {
            "tokens": directory / f"{prefix}.tokens.bin",
            "doc_offsets": directory / f"{prefix}.doc_offsets.bin",
            "token_bytes": directory / f"{prefix}.token_bytes.bin",
        }
        self.dtypes = {
            "tokens": token_dtype,
            "doc_offsets": "<u8",
            "token_bytes": "<u4",
        }
        self.streams = {
            name: stack.enter_context(path.open("xb"))
            for name, path in self.paths.items()
        }
        self.n_tokens = self.n_docs = self.n_bytes = 0
        write_values(self.streams["doc_offsets"], "<u8", [0])

    def append(self, ids, widths):
        self.n_tokens += len(ids)
        self.n_docs += 1
        self.n_bytes += sum(widths)
        write_values(self.streams["tokens"], self.dtypes["tokens"], ids)
        write_values(self.streams["token_bytes"], "<u4", widths)
        write_values(self.streams["doc_offsets"], "<u8", [self.n_tokens])

    def finish(self):
        for stream in self.streams.values():
            stream.close()
        files = {
            name: {
                "path": path.name,
                "dtype": self.dtypes[name],
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for name, path in self.paths.items()
        }
        return {
            "documents": self.n_docs,
            "tokens": self.n_tokens,
            "utf8_bytes": self.n_bytes,
            "files": files,
        }


def batches(docs, batch_size):
    batch, size = [], 0
    for doc in docs:
        if batch and (
            len(batch) >= batch_size or size + len(doc.data) > MAX_BATCH_BYTES
        ):
            yield batch
            batch, size = [], 0
        batch.append(doc)
        size += len(doc.data)
    if batch:
        yield batch


def write_split(stage, split, docs, encoder, append_eos, shard_max_tokens, batch_size):
    records, writer = [], None
    token_dtype = "<u2" if encoder.vocab_size <= 65536 else "<u4"
    with ExitStack() as stack:
        for batch in batches(docs, batch_size):
            for ids, widths in encoder.encode_batch(batch):
                if append_eos:
                    ids.append(encoder.eos_id)
                    widths.append(0)
                if writer is not None and writer.n_tokens + len(ids) > shard_max_tokens:
                    records.append(writer.finish())
                    stack.close()
                    writer = None
                if writer is None:
                    prefix = f"{split}-{len(records):05d}"
                    writer = ShardWriter(stack, stage, prefix, token_dtype)
                writer.append(ids, widths)
        if writer is not None:
            records.append(writer.finish())
    return records


def prepare(
    output,
    train,
    val,
    holdout,
    encoder,
    *,
    text_field="text",
    deduplicate=False,
    append_eos=False,
    shard_max_tokens=1_000_000,
    batch_size=128,
):
    if not (train or val):
        raise ValueError("Supply at least one train or validation input")
    if shard_max_tokens < 1 or batch_size < 1:
        raise ValueError("Shard token target and batch size must be positive")
    if append_eos and encoder.eos_id is None:
        raise ValueError("--append-eos requires --eos-id for this tokenizer")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    sources = {"train": [], "val": [], "holdout": []}
    rejections = {"train": Counter(), "val": Counter()}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "tokenizer": encoder.metadata,
        "append_eos": append_eos,
        "deduplicate": deduplicate,
        "text_field": text_field,
        "shard_max_tokens": shard_max_tokens,
        "sources": sources,
        "rejections": rejections,
        "splits": {},
    }
    with TemporaryDirectory(dir=output.parent, prefix=".flo-sr3-prep-") as work:
        stage = Path(work) / "output"
        stage.mkdir()
        with closing(sqlite3.connect(Path(work) / "filter.sqlite")) as db:
            # The scratch index is discarded on failure and never becomes a release artifact.
            db.execute("PRAGMA journal_mode=OFF")
            filter_ = DocumentFilter(db, deduplicate)
            for document in documents(holdout, text_field, sources["holdout"]):
                filter_.add_holdout(document)

            def accepted(split, paths):
                for document in documents(paths, text_field, sources[split]):
                    if split == "val":
                        filter_.add_holdout(document)
                    rejection = filter_.rejection(document, protect=split == "train")
                    if rejection:
                        rejections[split][rejection] += 1
                    else:
                        yield document

            for split, paths in (("val", val), ("train", train)):
                manifest["splits"][split] = write_split(
                    stage,
                    split,
                    accepted(split, paths),
                    encoder,
                    append_eos,
                    shard_max_tokens,
                    batch_size,
                )
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        stage.rename(output)
    return output / "manifest.json"


def verify_shard(root, prefix, shard, *, vocab_size, append_eos, eos_id):
    num_tokens, num_docs = shard["tokens"], shard["documents"]
    if not 0 < num_docs <= num_tokens:
        raise ValueError(f"{prefix}: invalid document or token count")
    dtypes = {
        "tokens": "<u2" if vocab_size <= 65536 else "<u4",
        "doc_offsets": "<u8",
        "token_bytes": "<u4",
    }
    with ExitStack() as stack:
        values = {}
        for name, dtype in dtypes.items():
            file = shard["files"][name]
            count = num_docs + 1 if name == "doc_offsets" else num_tokens
            size = count * TYPES[dtype][1]
            filename = f"{prefix}.{name}.bin"
            if (
                file["path"] != filename
                or file["dtype"] != dtype
                or file["size_bytes"] != size
            ):
                raise ValueError(f"{prefix}: invalid {name} metadata")
            path = root / filename
            if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                raise ValueError(
                    f"{filename}: expected a regular shard file of size {size}"
                )
            stream = stack.enter_context(path.open("rb"))
            if digest(stream) != file["sha256"]:
                raise ValueError(f"{filename}: SHA-256 mismatch")
            stream.seek(0)
            values[name] = read_values(stream, dtype)

        offsets = values["doc_offsets"]
        if next(offsets) != 0:
            raise ValueError(f"{prefix}: first document offset must be zero")
        end = next(offsets)
        documents_done = utf8_bytes = start = 0
        for pos, (token_id, width) in enumerate(
            zip(values["tokens"], values["token_bytes"], strict=True), 1
        ):
            if token_id >= vocab_size or pos > end:
                raise ValueError(
                    f"{prefix}: invalid token ID or document offset at token {pos}"
                )
            separator = append_eos and pos == end
            if separator and (token_id != eos_id or width != 0 or pos == start + 1):
                raise ValueError(f"{prefix}: invalid EOS at token {pos}")
            if not separator and (width == 0 or token_id == eos_id):
                raise ValueError(f"{prefix}: invalid content token at token {pos}")
            utf8_bytes += width
            if pos == end:
                documents_done += 1
                start = pos
                end = next(offsets, 0)
        if documents_done != num_docs or end != 0 or utf8_bytes != shard["utf8_bytes"]:
            raise ValueError(f"{prefix}: document offsets or UTF-8 byte total mismatch")


def verify(location):
    manifest_path = location / "manifest.json" if location.is_dir() else location
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != SCHEMA_VERSION or set(manifest["splits"]) != {
        "train",
        "val",
    }:
        raise ValueError("Unsupported manifest schema")
    tokenizer = manifest["tokenizer"]
    vocab_size, eos_id, append_eos = (
        tokenizer["vocab_size"],
        tokenizer["eos_id"],
        manifest["append_eos"],
    )
    if (
        type(append_eos) is not bool
        or type(vocab_size) is not int
        or not 0 < vocab_size <= 2**32
        or append_eos
        and eos_id is None
        or eos_id is not None
        and (type(eos_id) is not int or not 0 <= eos_id < vocab_size)
    ):
        raise ValueError("Invalid tokenizer metadata")
    totals = Counter(documents=0, tokens=0, utf8_bytes=0, shards=0)
    for split, shards in manifest["splits"].items():
        for i, shard in enumerate(shards):
            verify_shard(
                manifest_path.parent,
                f"{split}-{i:05d}",
                shard,
                vocab_size=vocab_size,
                append_eos=append_eos,
                eos_id=eos_id,
            )
            totals.update(
                {key: shard[key] for key in ("documents", "tokens", "utf8_bytes")}
            )
            totals["shards"] += 1
    return dict(totals)
