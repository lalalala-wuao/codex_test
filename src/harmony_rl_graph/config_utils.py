from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence


def _parser_destinations(parser: argparse.ArgumentParser) -> set[str]:
    return {
        action.dest
        for action in parser._actions
        if action.dest and action.dest != argparse.SUPPRESS
    }


def load_json_config(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig").strip())
    if not isinstance(payload, dict):
        raise ValueError("config json must be an object")
    return payload


def parse_args_with_json_config(parser: argparse.ArgumentParser, argv: Sequence[str] | None = None) -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config")
    pre_args, _ = pre_parser.parse_known_args(argv)
    if pre_args.config:
        config = load_json_config(pre_args.config)
        parser.set_defaults(**{key: value for key, value in config.items() if key in _parser_destinations(parser)})
    return parser.parse_args(argv)


def save_args_to_json(args: argparse.Namespace, path: str, exclude: tuple[str, ...] = ("config", "save_config")) -> Path:
    payload = {
        key: value
        for key, value in vars(args).items()
        if key not in exclude
    }
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path

