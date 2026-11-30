"""Logging setup for the command-line entry points.

Library modules only call `logging.getLogger(__name__)`. Configuring handlers on import would change the
logging of any program that imports staticlm, so only the `cli()` functions call `configure_cli_logging`.
"""

import logging


def configure_cli_logging() -> None:
    """Show INFO messages from staticlm and WARNING and above from everything else.

    `__main__` is raised too, because a script run directly logs under that name, not under `staticlm`.
    """
    logging.basicConfig(level=logging.WARNING, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logging.getLogger('staticlm').setLevel(logging.INFO)
    logging.getLogger('__main__').setLevel(logging.INFO)
