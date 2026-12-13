"""Command-line interface: gen / build-set / mark / stats / replay / verify."""

from __future__ import annotations

import argparse
import json
import random
import sys

from . import service
from .generators import GenerationError
from .ir import (
    ALL_CONSTRAINTS,
    ALL_LENSES,
    ATTEMPT_STATUSES,
    ERROR_TYPES,
    STRUCTURE_LENSES,
)
from .service import _combo_deck, _derive_seed  # noqa: F401  (re-exported helpers)


def _print_result(result: dict) -> None:
    for entry in result["items"]:
        print(entry["id"])
    paths = result["paths"]
    print(f"workbook:    {paths['workbook']}")
    print(f"answers:     {paths['answers']}")
    print(f"resolutions: {paths['resolutions']}")
    print(f"items:       {paths['items']}")


def _cmd_gen(args) -> int:
    result = service.generate_set(
        args.db, args.seed, args.count, args.difficulty,
        structure=args.structure, lens=args.lens, constraint=args.constraint,
        fuvest=getattr(args, "fuvest", False), out_dir=args.out_dir,
        lang=getattr(args, "lang", "en"),
    )
    _print_result(result)
    return 0


def _cmd_build_set(args) -> int:
    result = service.build_history_set(
        args.db, args.seed, args.count, args.difficulty,
        structure=args.structure, fuvest=getattr(args, "fuvest", False),
        out_dir=args.out_dir, lang=getattr(args, "lang", "en"),
    )
    _print_result(result)
    return 0


def _cmd_mark(args) -> int:
    result = service.mark_attempt(
        args.db, args.item_id, args.status, args.error_type, args.seconds)
    print(f"recorded attempt {result['attempt_id']} for {args.item_id}: {args.status}")
    return 0


def _cmd_stats(args) -> int:
    print(json.dumps(service.get_stats(args.db), indent=2, sort_keys=True))
    return 0


def _cmd_replay(args) -> int:
    try:
        identical = service.replay_item(args.db, args.item_id)
    except KeyError:
        print(f"unknown item_id {args.item_id!r}", file=sys.stderr)
        return 2
    if identical:
        print(f"OK replay identical: {args.item_id}")
        return 0
    print(f"MISMATCH: regenerated item differs from stored {args.item_id}",
          file=sys.stderr)
    return 1


def _cmd_verify(args) -> int:
    if not args.item_id and not args.all:
        print("verify needs --item-id or --all", file=sys.stderr)
        return 2
    try:
        results = service.verify_items(args.db, args.item_id, args.all)
    except KeyError:
        print(f"unknown item_id {args.item_id!r}", file=sys.stderr)
        return 2
    failures = 0
    for result in results:
        if result["ok"]:
            print(f"OK {result['id']} ({len(result['checks'])} checks)")
        else:
            failures += 1
            print(f"FAIL {result['id']}: {result['error']}", file=sys.stderr)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="theworkbook", description=__doc__)
    parser.add_argument("--db", default="workbook.db",
                        help="SQLite history file (default: workbook.db)")
    # --db is also accepted after the subcommand (SUPPRESS keeps the
    # top-level value instead of overwriting it with a subparser default).
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", default=argparse.SUPPRESS,
                        help="SQLite history file (default: workbook.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("gen", parents=[common], help="generate items from a master seed")
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--count", type=int, default=1)
    gen.add_argument("--structure", choices=sorted(STRUCTURE_LENSES), default=None)
    gen.add_argument("--lens", choices=ALL_LENSES, default=None)
    gen.add_argument("--constraint", choices=ALL_CONSTRAINTS, default=None)
    gen.add_argument("--difficulty", type=int, choices=(1, 2, 3), default=2)
    gen.add_argument("--lang", choices=("en", "pt", "es"), default="en",
                     help="exercise language (non-English: fused_problem + quadratic)")
    gen.add_argument("--fuvest", action="store_true",
                     help="fused two-concept FUVEST problems only, balanced across the 5 blocks")
    gen.add_argument("--out-dir", default="out")
    gen.set_defaults(func=_cmd_gen)

    bs = sub.add_parser("build-set", parents=[common], help="history-weighted set")
    bs.add_argument("--seed", type=int, required=True)
    bs.add_argument("--count", type=int, default=6)
    bs.add_argument("--structure", choices=sorted(STRUCTURE_LENSES), default=None)
    bs.add_argument("--difficulty", type=int, choices=(1, 2, 3), default=2)
    bs.add_argument("--lang", choices=("en", "pt", "es"), default="en",
                     help="exercise language (non-English: fused_problem + quadratic)")
    bs.add_argument("--fuvest", action="store_true",
                     help="fused two-concept FUVEST problems only (history-weighted)")
    bs.add_argument("--out-dir", default="out")
    bs.set_defaults(func=_cmd_build_set)

    mark = sub.add_parser("mark", parents=[common], help="record an attempt against a stored item")
    mark.add_argument("--item-id", required=True)
    mark.add_argument("--status", choices=ATTEMPT_STATUSES, required=True)
    mark.add_argument("--error-type", choices=ERROR_TYPES, default=None)
    mark.add_argument("--seconds", type=float, default=None)
    mark.set_defaults(func=_cmd_mark)

    stats = sub.add_parser("stats", parents=[common], help="print items/attempts/weights as JSON")
    stats.set_defaults(func=_cmd_stats)

    replay = sub.add_parser("replay", parents=[common], help="regenerate a stored item from its seed")
    replay.add_argument("--item-id", required=True)
    replay.set_defaults(func=_cmd_replay)

    verify = sub.add_parser("verify", parents=[common], help="run the oracle over stored items")
    verify.add_argument("--item-id", default=None)
    verify.add_argument("--all", action="store_true")
    verify.set_defaults(func=_cmd_verify)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except GenerationError as exc:
        print(f"generation failed: {exc}", file=sys.stderr)
        return 1
    except (ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
