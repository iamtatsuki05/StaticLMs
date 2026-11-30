import json
import tomllib
from pathlib import Path
from typing import Any, cast

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a configuration file into a dict.

    Args:
        path: Path to a `.json`, `.yaml`/`.yml`, or `.toml` file.

    Returns:
        The parsed top-level mapping.

    Raises:
        ValueError: If the extension is not supported.
        TypeError: If the file does not contain a mapping at the top level.
    """
    path = Path(path)
    ext = path.suffix.lower()
    text = path.read_text(encoding='utf-8')

    if ext == '.json':
        data = json.loads(text)
    elif ext in ('.yaml', '.yml'):
        data = yaml.safe_load(text)
    elif ext == '.toml':
        data = tomllib.loads(text)
    else:
        raise ValueError(f'Unsupported config file format: {ext}')

    if not isinstance(data, dict):
        raise TypeError(f'Config file {str(path)!r} did not return a dict, got {type(data).__name__}')

    return cast(dict[str, Any], data)
