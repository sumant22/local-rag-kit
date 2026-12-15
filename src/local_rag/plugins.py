"""Client plugins: Python modules named in RAG_PLUGINS, imported once before the pipeline runs.

A plugin is an ordinary module in the client's repository, for example
`client_plugins/html_loader.py`, listed as `RAG_PLUGINS=client_plugins.html_loader`. When
imported it extends the kit through the public API only, e.g. `local_rag.register_loader(...)`;
it never edits or imports the kit's internal modules, so kit upgrades do not break it.

Plugins run with the same rights as the kit: list only code you trust.
"""

import importlib
import re
import sys

from .errors import LocalRagError
from .settings import PROJECT_ROOT, get_settings

MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*")
_loaded: list[str] = []


def plugin_names() -> list[str]:
    """Module names from RAG_PLUGINS (comma-separated), in order, without duplicates."""
    names = [name.strip() for name in get_settings().plugins.split(",")]
    return list(dict.fromkeys(name for name in names if name))


def loaded_plugins() -> list[str]:
    return list(_loaded)


def load_plugins() -> list[str]:
    """Import every plugin named in RAG_PLUGINS that is not loaded yet; return all loaded names."""
    # Plugins live in the client's repository (the project root). Appended, not prepended,
    # so a client file can never shadow an installed package of the same name.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.append(str(PROJECT_ROOT))
    for name in plugin_names():
        if name in _loaded:
            continue
        if not MODULE_NAME.fullmatch(name):
            raise LocalRagError(
                f"RAG_PLUGINS: '{name}' is not a Python module name such as client_plugins.html_loader."
            )
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            raise LocalRagError(
                f"Plugin '{name}' (RAG_PLUGINS) could not be imported: {error}. "
                f"Plugins are imported from the project root ({PROJECT_ROOT}) or the installed packages."
            ) from error
        except LocalRagError as error:
            raise LocalRagError(f"Plugin '{name}': {error}") from error
        except Exception as error:
            raise LocalRagError(f"Plugin '{name}' failed while loading: {error!r}") from error
        _loaded.append(name)
    return list(_loaded)
