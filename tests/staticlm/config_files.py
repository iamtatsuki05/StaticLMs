"""Write a flat argument mapping as a YAML, JSON or TOML config file, by the file's suffix."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml


def toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)  # a JSON string is a TOML basic string
    if isinstance(value, list):
        return '[' + ', '.join(toml_value(item) for item in value) + ']'
    if isinstance(value, dict):
        return '{' + ', '.join(f'{key} = {toml_value(item)}' for key, item in value.items()) + '}'
    raise TypeError(f'TOML has no form for {value!r}')


def to_toml(config: dict[str, Any]) -> str:
    """`config` as TOML, its dict values as `[tables]` after the top-level keys, as TOML requires."""
    tables = {name: value for name, value in config.items() if isinstance(value, dict)}
    lines = [f'{name} = {toml_value(value)}' for name, value in config.items() if name not in tables]
    for name, table in tables.items():
        lines += ['', f'[{name}]', *(f'{key} = {toml_value(value)}' for key, value in table.items())]
    return '\n'.join(lines) + '\n'


WRITERS: dict[str, Callable[[dict[str, Any]], str]] = {'.yaml': yaml.safe_dump, '.json': json.dumps, '.toml': to_toml}


def write_config(path: Path, config: dict[str, Any]) -> Path:
    path.write_text(WRITERS[path.suffix](config), encoding='utf-8')
    return path
