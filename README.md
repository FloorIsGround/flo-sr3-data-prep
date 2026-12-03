# Flo-SR3 Data Prep

Turn local UTF-8 documents into verified token shards for language-model pretraining. The CLI runs on CPU and downloads the pinned [Flo-SR3 tokenizer](https://huggingface.co/FloorIsAwake/Flo-SR3) on first use. It also accepts compatible Hugging Face ByteLevel tokenizers.

## Quick start

Requires Python 3.10 or newer. From a clone:

```bash
python -m pip install .
flo-sr3-data-prep prepare \
  --train examples/train.jsonl \
  --val examples/val.jsonl \
  --deduplicate --append-eos \
  --output shards
flo-sr3-data-prep verify shards
```

The example produces two shards with five documents. Install with `python -m pip install '.[parquet]'` for Parquet input. The same CLI is available via `python -m flo_sr3_data_prep`.

## Prepare a corpus

- Repeat `--train`, `--val`, and `--holdout` for multiple files. Each `.txt` file is one document. Each row in `.jsonl` or `.parquet` is one document. Use `--text-field` to change the default field from `text`.
- Validation and holdout text protect the training split from normalized exact matches and shared consecutive eight-word windows. The filter case-folds and extracts Unicode word sequences. For punctuation-only documents it compares the original bytes for exact matches. Holdout inputs are used only for filtering. This checks overlap against the supplied inputs.
- `--deduplicate` keeps the first occurrence of normalized documents within each split. Files and rows are processed in input order. Empty documents are skipped and counted in the manifest. Whitespace, line endings, and literal reserved-token spellings are preserved.
- `--append-eos` adds one EOS per emitted document with a byte width of zero. Omit the flag for content-only output. With Flo-SR3, EOS and BOS share ID 0, and PAD is ID 1. Plain text containing their spellings encodes as ordinary content.
- `--shard-max-tokens` is a soft limit. A document larger than the limit gets its own shard. `--batch-size` sets the maximum documents per batch, and batches are also limited to 8 MiB of input text except for a single larger document. The output directory must be new. A run publishes it only after all shards and the manifest are written.

The default tokenizer is `FloorIsAwake/Flo-SR3` at commit
`463a115ce51e4b883790b088cf022d20d08c86a4`. The CLI verifies the original
`tokenizer.json` bytes against SHA-256
`7c8c809f9c5ae6e18e91cc54b229728ba257ddce83bdcc5fad2de9d74e32f285`.
The download uses the public Hugging Face cache. To run with a local copy, pass
`--tokenizer /path/to/tokenizer.json`. A custom Hub ID requires a full commit SHA
via `--revision`. For a custom or local tokenizer, use `--tokenizer-sha256` to
pin the file hash and `--eos-id` with `--append-eos` to select a reserved EOS.
The tokenizer must have a ByteLevel decoder, contiguous vocabulary IDs, and
losslessly encode the input. A failed round trip stops the build.

## Read the shards

`manifest.json` records the format version, tokenizer identity, source hashes,
filtering counts, and the ordered shards for each split. All shard arrays are
little-endian.

| File suffix | Type | Contents |
| --- | --- | --- |
| `.tokens.bin` | `uint16` or `uint32` | Concatenated token IDs. Flo-SR3 uses `uint16`. |
| `.doc_offsets.bin` | `uint64` | Cumulative token offsets, including initial zero and the final token count. |
| `.token_bytes.bin` | `uint32` | The number of original UTF-8 bytes represented by each token. EOS contributes zero bytes. |

For example, with NumPy installed, this reads the first document from the first
training shard. The arrays are memory-mapped.

```python
import json
from pathlib import Path

import numpy as np

root = Path("shards")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
files = manifest["splits"]["train"][0]["files"]


def read(name):
    entry = files[name]
    return np.memmap(root / entry["path"], dtype=entry["dtype"], mode="r")


offsets = read("doc_offsets")
first_document = read("tokens")[int(offsets[0]) : int(offsets[1])]
```

Document offsets let trainers choose their own packing, context windows, and
loss masks. `verify` runs locally from the manifest and shards, and checks file
hashes, sizes, ID ranges, document offsets, EOS placement, and byte totals.

## Check batch parity

Run the same fixture twice with different batch sizes. Warm the Hub cache
with the quick start first so download time stays out of the measurement.
For a throughput measurement, substitute a larger local corpus and report the
corpus hash, CPU, thread count, elapsed time, and peak RSS with the results.

```bash
for batch in 1 128; do
  RAYON_NUM_THREADS=2 time -p flo-sr3-data-prep prepare \
    --train examples/train.jsonl --append-eos --batch-size "$batch" \
    --output "batch-$batch"
  flo-sr3-data-prep verify "batch-$batch"
done
diff -r batch-1 batch-128
```

## License

The code and synthetic examples are MIT-licensed. Flo-SR3 and any input
corpora are distributed under their respective terms. Token shards are a
reversible representation of the input text, so check the source terms before
sharing shards.
