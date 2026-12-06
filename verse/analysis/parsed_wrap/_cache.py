"""On-disk cache for sensor-program bounds.

Verification calls a sensor many times on the same input boxes, so computed bounds are cached across runs.
A cache entry is keyed by everything the result depends on: the source code of the functions involved, the
input bounds, every option that changes the computation, and the Verse version. Editing a sensor function
therefore never returns bounds computed for its old body.

The cache lives in ``$VERSE_CACHE_DIR`` if set, otherwise in the user cache directory
(``~/Library/Caches/verse`` on macOS, ``$XDG_CACHE_HOME/verse`` or ``~/.cache/verse`` elsewhere).
"""
import hashlib
import inspect
import os
import pickle
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any, Callable, Optional


def cache_root() -> Path:
    env = os.environ.get("VERSE_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "verse"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "verse"


def cache_dir(kind: str) -> Path:
    d = cache_root() / "parsed_wrap" / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def function_fingerprint(func: Optional[Callable]) -> str:
    """Name and source of a function (bytecode and constants when the source is unavailable)."""
    if func is None:
        return "None"
    if isinstance(func, str):
        return func
    try:
        src = textwrap.dedent(inspect.getsource(func))
    except (OSError, TypeError):
        code = getattr(func, "__code__", None)
        src = repr((code.co_code, code.co_consts, code.co_names)) if code is not None else repr(func)
    return f"{getattr(func, '__qualname__', repr(func))}\n{src}"


def object_fingerprint(obj: Any) -> str:
    """Stable fingerprint of a map or mode; falls back to the type name when the object cannot be pickled."""
    if obj is None:
        return "None"
    try:
        return hashlib.sha256(pickle.dumps(obj, protocol=4)).hexdigest()
    except Exception:
        return f"{type(obj).__module__}.{type(obj).__qualname__}:{obj!r}"


def make_key(*parts: Any) -> str:
    from verse import __version__

    h = hashlib.sha256()
    for part in (__version__,) + parts:
        h.update(repr(part).encode())
        h.update(b"\x00")
    return h.hexdigest()


def load(kind: str, key: str):
    path = cache_dir(kind) / f"{key}.pkl"
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None  # unreadable or partially written entry: recompute


def store(kind: str, key: str, value) -> None:
    d = cache_dir(kind)
    # write to a temporary file and rename, so parallel workers never read a partial entry
    fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        pickle.dump(value, f)
    os.replace(tmp, d / f"{key}.pkl")


def clear(kind: str) -> None:
    d = cache_root() / "parsed_wrap" / kind
    if d.exists():
        for f in d.glob("*.pkl"):
            f.unlink()
