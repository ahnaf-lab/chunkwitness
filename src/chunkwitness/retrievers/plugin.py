"""Adapter hook for loading a user-supplied retriever or embedding function
from outside this package.

A plugin is named with a `target:attribute` spec, where `target` is either a
dotted Python module path (resolved with `importlib.import_module`, exactly
like any other import) or a filesystem path to a `.py` file (loaded with
`importlib.util`, with no `eval`/`exec` of untrusted text). `attribute` is the
name of a retriever instance, a retriever factory, or an embedding function
defined in that module.
"""

import importlib
import importlib.util
import inspect
import re
from pathlib import Path
from typing import Any, Callable, Sequence

_SPEC_RE = re.compile(r"^(?P<target>.+):(?P<attr>[A-Za-z_][A-Za-z0-9_]*)$")


class PluginError(ValueError):
    """Raised when a plugin spec can't be parsed or loaded."""


def _split_spec(spec: str) -> tuple[str, str]:
    match = _SPEC_RE.match(spec)
    if not match:
        raise PluginError(
            f"invalid plugin spec {spec!r}; expected 'module.path:attribute' "
            "or '/path/to/file.py:attribute'"
        )
    return match.group("target"), match.group("attr")


def _load_module(target: str):
    path = Path(target)
    if path.suffix == ".py":
        if not path.is_file():
            raise PluginError(f"plugin file not found: {target}")
        module_spec = importlib.util.spec_from_file_location(path.stem, path)
        if module_spec is None or module_spec.loader is None:
            raise PluginError(f"could not load plugin file: {target}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        return module
    try:
        return importlib.import_module(target)
    except ImportError as exc:
        raise PluginError(f"could not import plugin module {target!r}: {exc}") from exc


def load_attr(spec: str) -> Any:
    """Load the attribute named after the colon in `spec`."""
    target, attr_name = _split_spec(spec)
    module = _load_module(target)
    try:
        return getattr(module, attr_name)
    except AttributeError as exc:
        raise PluginError(f"{target!r} has no attribute {attr_name!r}") from exc


def load_retriever(spec: str) -> Any:
    """Load a user-supplied retriever from `spec`.

    The target attribute may be a ready-to-use retriever instance (an object
    with `index` and `retrieve` methods), a retriever class, or a
    zero-argument factory function; classes and factories are called with no
    arguments to produce the instance.
    """
    attr = load_attr(spec)
    if inspect.isclass(attr) or inspect.isfunction(attr) or inspect.isbuiltin(attr):
        instance = attr()
    elif hasattr(attr, "index") and hasattr(attr, "retrieve"):
        instance = attr
    elif callable(attr):
        instance = attr()
    else:
        raise PluginError(
            f"plugin {spec!r} must be a retriever instance, a retriever "
            "class, or a zero-argument factory that returns one"
        )
    if not (hasattr(instance, "index") and hasattr(instance, "retrieve")):
        raise PluginError(
            f"plugin {spec!r} did not resolve to an object with index() "
            "and retrieve() methods"
        )
    return instance


def load_embedding_fn(spec: str) -> Callable[[str], Sequence[float]]:
    """Load a user-supplied `embed(text: str) -> vector` function."""
    attr = load_attr(spec)
    if not callable(attr):
        raise PluginError(f"plugin {spec!r} must be a callable embed(text) -> vector function")
    return attr
