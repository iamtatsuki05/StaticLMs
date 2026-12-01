"""Write a flat argument mapping as a YAML or JSON config file, by the file's suffix."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

WRITERS: dict[str, Callable[[dict[str, Any]], str]] = {'.yaml': yaml.safe_dump, '.json': json.dumps}


def write_config(path: Path, config: dict[str, Any]) -> Path:
    path.write_text(WRITERS[path.suffix](config), encoding='utf-8')
    return path
