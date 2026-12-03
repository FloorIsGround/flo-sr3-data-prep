"""Load a pinned ByteLevel tokenizer and recover each token's exact UTF-8 bytes."""

import hashlib
import json
import re
from pathlib import Path

from tokenizers import Tokenizer

FLO_SR3 = "FloorIsAwake/Flo-SR3"
FLO_SR3_REVISION = "463a115ce51e4b883790b088cf022d20d08c86a4"
FLO_SR3_SHA256 = "7c8c809f9c5ae6e18e91cc54b229728ba257ddce83bdcc5fad2de9d74e32f285"


def byte_level_alphabet():
    # Hugging Face ByteLevel maps each byte to one reversible Unicode symbol.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    alphabet = {chr(byte): byte for byte in visible}
    hidden = sorted(set(range(256)) - set(visible))
    alphabet.update({chr(256 + index): byte for index, byte in enumerate(hidden)})
    return alphabet


class ByteLevelEncoder:
    def __init__(self, data, *, name, revision=None, expected_sha256=None, eos_id=None):
        sha256 = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and sha256 != expected_sha256.lower():
            raise ValueError("tokenizer.json SHA-256 mismatch")
        config = json.loads(data)
        if (config.get("decoder") or {}).get("type") != "ByteLevel":
            raise ValueError("Expected a tokenizer with a ByteLevel decoder")
        if config["model"].get("dropout"):
            raise ValueError("BPE dropout prevents deterministic shard output")
        self.backend = Tokenizer.from_str(data.decode("utf-8"))
        self.backend.no_padding()
        self.backend.no_truncation()
        self.backend.encode_special_tokens = True
        self.vocab_size = self.backend.get_vocab_size()
        alphabet = byte_level_alphabet()
        special = {
            token_id
            for token_id, token in self.backend.get_added_tokens_decoder().items()
            if token.special
        }
        if eos_id is not None and eos_id not in special:
            raise ValueError("EOS ID must be a special token in tokenizer.json")
        self.eos_id = eos_id
        pieces = [None] * self.vocab_size
        for token, token_id in self.backend.get_vocab().items():
            if not 0 <= token_id < self.vocab_size:
                raise ValueError("Tokenizer vocabulary IDs must be contiguous")
            if (
                token_id not in special
                and token
                and all(char in alphabet for char in token)
            ):
                pieces[token_id] = bytes(alphabet[char] for char in token)
        self.pieces = pieces
        self.widths = [len(piece) if piece is not None else 0 for piece in pieces]
        self.metadata = {
            "name": name,
            "revision": revision,
            "sha256": sha256,
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
        }

    def encode_batch(self, documents):
        texts = [doc.text for doc in documents]
        for document, encoding in zip(
            documents,
            self.backend.encode_batch_fast(texts, add_special_tokens=False),
            strict=True,
        ):
            ids = encoding.ids
            pieces = [self.pieces[token_id] for token_id in ids]
            if None in pieces or b"".join(pieces) != document.data:
                raise ValueError(
                    f"{document.location}: tokenizer failed exact UTF-8 recovery"
                )
            yield ids, [self.widths[token_id] for token_id in ids]


def load_tokenizer(name=None, revision=None, expected_sha256=None, eos_id=None):
    if name is None or name == FLO_SR3:
        if revision is not None and revision != FLO_SR3_REVISION:
            raise ValueError(
                f"{FLO_SR3} defaults to the verified revision {FLO_SR3_REVISION}"
            )
        if expected_sha256 is not None and expected_sha256.lower() != FLO_SR3_SHA256:
            raise ValueError("Expected the published Flo-SR3 tokenizer SHA-256")
        if eos_id is not None and eos_id != 0:
            raise ValueError("Flo-SR3 EOS ID is 0")
        name, revision, expected_sha256, eos_id = (
            FLO_SR3,
            FLO_SR3_REVISION,
            FLO_SR3_SHA256,
            0,
        )

    path = Path(name).expanduser()
    if path.exists():
        if revision is not None:
            raise ValueError("--revision applies to Hub tokenizers")
        path = path / "tokenizer.json" if path.is_dir() else path
        artifact_name = path.name
    else:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision or ""):
            raise ValueError(
                "Supply a local tokenizer.json or a Hub ID with a full commit SHA"
            )
        from huggingface_hub import hf_hub_download

        path = Path(
            hf_hub_download(
                name,
                "tokenizer.json",
                revision=revision,
                token=False,
                endpoint="https://huggingface.co",
            )
        )
        artifact_name = name

    return ByteLevelEncoder(
        path.read_bytes(),
        name=artifact_name,
        revision=revision,
        expected_sha256=expected_sha256,
        eos_id=eos_id,
    )
