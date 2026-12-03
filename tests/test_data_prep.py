import hashlib
import json
import struct
from itertools import pairwise

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from flo_sr3_data_prep.cli import main
from flo_sr3_data_prep.encoding import ByteLevelEncoder, load_tokenizer
from flo_sr3_data_prep.shards import prepare, verify


@pytest.fixture
def tokenizer_path(tmp_path):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["written for these tests", "café café 👩🏽‍💻"],
        trainer=trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>", "<|pad|>"],
        ),
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path), pretty=True)
    return path


def read_manifest(output):
    return json.loads((output / "manifest.json").read_bytes())


def train_documents(output):
    for shard in read_manifest(output)["splits"]["train"]:
        ids = [
            i
            for (i,) in struct.iter_unpack(
                "<H", (output / shard["files"]["tokens"]["path"]).read_bytes()
            )
        ]
        offsets = [
            i
            for (i,) in struct.iter_unpack(
                "<Q", (output / shard["files"]["doc_offsets"]["path"]).read_bytes()
            )
        ]
        yield from (ids[a:b] for a, b in pairwise(offsets))


def test_literal_utf8_eos_and_batch_size_parity(tmp_path, tokenizer_path):
    first, second = tmp_path / "lines.txt", tmp_path / "rows.jsonl"
    text = "One\r\ná عربى 👩🏽‍💻\x00 <|endoftext|> <|pad|>"
    first.write_bytes(text.encode("utf-8"))
    second.write_text('{"text":"two"}\n{"text":""}\n', encoding="utf-8")
    outputs = [tmp_path / "single", tmp_path / "batch"]
    for output, batch_size in zip(outputs, (1, 128), strict=True):
        assert (
            main(
                [
                    "prepare",
                    "--tokenizer",
                    str(tokenizer_path),
                    "--eos-id",
                    "0",
                    "--append-eos",
                    "--train",
                    str(first),
                    "--train",
                    str(second),
                    "--output",
                    str(output),
                    "--batch-size",
                    str(batch_size),
                    "--shard-max-tokens",
                    "2",
                ]
            )
            == 0
        )
        assert main(["verify", str(output / "manifest.json")]) == 0
    assert {p.name: p.read_bytes() for p in outputs[0].iterdir()} == {
        p.name: p.read_bytes() for p in outputs[1].iterdir()
    }
    assert verify(outputs[0])["utf8_bytes"] == len(text.encode()) + 3
    manifest = read_manifest(outputs[0])
    assert (
        manifest["tokenizer"]["sha256"]
        == hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    )
    assert manifest["rejections"]["train"] == {"empty": 1}
    raw = Tokenizer.from_file(str(tokenizer_path))
    encoded = list(train_documents(outputs[0]))
    assert len(encoded) == 2
    for ids, source in zip(encoded, (text, "two"), strict=True):
        assert ids[-1] == 0
        assert not set(ids[:-1]) & {0, 1}
        assert raw.decode(ids[:-1], skip_special_tokens=False) == source


def test_holdout_and_deduplicate(tmp_path, tokenizer_path):
    train, val, held = (
        tmp_path / f"{split}.jsonl" for split in ("train", "val", "held")
    )
    rows = {
        train: [
            "One! Two",
            "one two",
            "Val only",
            "we saw red blue green yellow white black orange violet",
            "we saw red blue green yellow white black orange",
            "!!!",
            "???",
        ],
        val: ["val only", "Val only!!"],
        held: ["red blue green yellow white black orange violet", ""],
    }
    for path, lines in rows.items():
        path.write_text(
            "".join(json.dumps({"body": row}) + "\n" for row in lines), encoding="utf-8"
        )
    output = tmp_path / "out"
    prepare(
        output,
        [train],
        [val],
        [held],
        load_tokenizer(str(tokenizer_path)),
        text_field="body",
        deduplicate=True,
    )
    manifest = read_manifest(output)
    assert manifest["rejections"] == {
        "train": {"duplicate": 1, "holdout_overlap": 2},
        "val": {"duplicate": 1},
    }
    assert manifest["splits"]["train"][0]["documents"] == 4
    assert manifest["splits"]["val"][0]["documents"] == 1
    assert verify(output)["documents"] == 5


def test_parquet_input(tmp_path, tokenizer_path):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "rows.parquet"
    parquet.write_table(
        arrow.table({"body": ["α", "b\r\nc"], "unused": [1, 2]}), path, row_group_size=1
    )
    output = tmp_path / "out"
    prepare(
        output, [path], [], [], load_tokenizer(str(tokenizer_path)), text_field="body"
    )
    assert verify(output)["utf8_bytes"] == len("αb\r\nc".encode())


def test_invalid_input_leaves_no_output(tmp_path, tokenizer_path):
    path, output = tmp_path / "broken.jsonl", tmp_path / "out"
    path.write_bytes(b'{"text":"ok"}\n{"text":"also ok"}\n{"text":1}\n')
    with pytest.raises(TypeError, match="broken.jsonl:3"):
        prepare(
            output, [path], [], [], load_tokenizer(str(tokenizer_path)), batch_size=1
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".flo-sr3-prep-*"))


def test_existing_output_and_corruption(tmp_path, tokenizer_path):
    path, output = tmp_path / "doc.txt", tmp_path / "out"
    path.write_bytes(b"one")
    tokenizer = load_tokenizer(str(tokenizer_path))
    prepare(output, [path], [], [], tokenizer)
    with pytest.raises(FileExistsError):
        prepare(output, [path], [], [], tokenizer)
    shard = output / "train-00000.tokens.bin"
    original = shard.read_bytes()
    shard.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify(output)


def test_verify_rejects_out_of_range_ids_even_with_matching_hash(
    tmp_path, tokenizer_path
):
    path, output = tmp_path / "doc.txt", tmp_path / "out"
    path.write_bytes(b"one")
    prepare(output, [path], [], [], load_tokenizer(str(tokenizer_path)))
    shard = output / "train-00000.tokens.bin"
    data = b"\xff\xff" + shard.read_bytes()[2:]
    shard.write_bytes(data)
    manifest = read_manifest(output)
    manifest["splits"]["train"][0]["files"]["tokens"]["sha256"] = hashlib.sha256(
        data
    ).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid token ID"):
        verify(output)


def test_wrong_sha256_and_non_bytelevel(tokenizer_path):
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_tokenizer(str(tokenizer_path), expected_sha256="0" * 64)
    content = json.loads(tokenizer_path.read_bytes())
    content["decoder"] = None
    with pytest.raises(ValueError, match="ByteLevel decoder"):
        ByteLevelEncoder(json.dumps(content).encode(), name="test")


def test_encoded_content_must_preserve_input_bytes(tmp_path, tokenizer_path):
    path, output = tmp_path / "doc.txt", tmp_path / "out"
    path.write_bytes(b"UPPER")
    content = json.loads(tokenizer_path.read_bytes())
    content["normalizer"] = {"type": "Lowercase"}
    encoder = ByteLevelEncoder(json.dumps(content).encode(), name="test")
    with pytest.raises(ValueError, match="failed exact UTF-8 recovery"):
        prepare(output, [path], [], [], encoder)
    assert not output.exists()
