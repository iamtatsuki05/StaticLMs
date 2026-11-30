import logging
from pathlib import Path
from typing import Any

from staticlm.common.utils.file.config import load_config

logger = logging.getLogger(__name__)


def load_cli_config(config_file_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
    """Load a config file and apply command-line overrides.

    A dotted key such as `training.max_steps` replaces one value inside a nested section, so a
    single flag can change one field without restating the whole section.

    Args:
        config_file_path: Config file to start from. `None` starts from an empty mapping.
        **kwargs: Overrides. Dots in a key address nested mappings.

    Returns:
        The merged configuration.

    Raises:
        TypeError: If a dotted key passes through a value that is not a mapping.
    """
    if config_file_path:
        logger.info(f'Loading configuration from {config_file_path}')
        merged = load_config(config_file_path)
    else:
        merged = {}
        logger.info('No config file provided; using runtime arguments only.')

    for key, value in kwargs.items():
        *parents, leaf = key.split('.')
        node = merged
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise TypeError(f'Cannot override {key!r}: {part!r} is not a mapping')
        node[leaf] = value
    if kwargs:
        logger.info(f'Applied overrides: {list(kwargs)}')
    return merged
