"""Command-line interface for preparing and verifying local training data."""

import argparse
import json
import sys
from pathlib import Path

from .encoding import load_tokenizer
from .shards import prepare, verify


def main(argv=None):
    parser = argparse.ArgumentParser(prog="flo-sr3-data-prep", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("prepare", help="Write document-aligned binary shards")
    build.add_argument(
        "--train", action="append", type=Path, default=[], metavar="FILE"
    )
    build.add_argument("--val", action="append", type=Path, default=[], metavar="FILE")
    build.add_argument(
        "--holdout", action="append", type=Path, default=[], metavar="FILE"
    )
    build.add_argument("--output", required=True, type=Path, metavar="DIR")
    build.add_argument("--text-field", default="text")
    build.add_argument(
        "--tokenizer",
        help="Local tokenizer.json, directory, or Hugging Face repository ID",
    )
    build.add_argument(
        "--revision", help="Full Hugging Face commit SHA for a custom Hub tokenizer"
    )
    build.add_argument(
        "--tokenizer-sha256", help="Expected SHA-256 of a custom tokenizer.json"
    )
    build.add_argument(
        "--eos-id", type=int, help="EOS special-token ID for a custom tokenizer"
    )
    build.add_argument("--append-eos", action="store_true")
    build.add_argument(
        "--deduplicate", action="store_true", help="Drop repeated normalized documents"
    )
    build.add_argument("--shard-max-tokens", type=int, default=1_000_000)
    build.add_argument("--batch-size", type=int, default=128)
    check = commands.add_parser("verify", help="Verify a shard directory or manifest")
    check.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            print(json.dumps(verify(args.manifest), sort_keys=True))
            return 0
        if not (args.train or args.val):
            build.error("supply --train or --val")
        if args.tokenizer is None and (args.revision or args.tokenizer_sha256):
            build.error("--revision and --tokenizer-sha256 require --tokenizer")
        encoder = load_tokenizer(
            args.tokenizer, args.revision, args.tokenizer_sha256, args.eos_id
        )
        manifest = prepare(
            args.output,
            args.train,
            args.val,
            args.holdout,
            encoder,
            text_field=args.text_field,
            deduplicate=args.deduplicate,
            append_eos=args.append_eos,
            shard_max_tokens=args.shard_max_tokens,
            batch_size=args.batch_size,
        )
        print(manifest)
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        StopIteration,
    ) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 1
