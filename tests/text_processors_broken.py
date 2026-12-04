"""A processor module that fails while it is imported: it needs a package that is not installed."""

import a_package_that_is_not_installed  # type: ignore[import-not-found]  # noqa: F401
