"""Serve DuckDB's file operations from an fsspec filesystem.

``Connection.register_filesystem`` registers a DuckDB file system whose callbacks call the
adapter below. The callbacks run on DuckDB's threads, so the adapter keeps no state of its
own: reads are positional ``cat_file`` calls, which several threads can make on one file at
once, and each written file is its own fsspec file object.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Iterable, Mapping
from typing import Any, Protocol

# DUCKDB_V2_FILE_TYPE values.
REGULAR = 1
DIRECTORY = 2
OTHER = 4

# What DuckDB learns about a path: its type, size, modification time in microseconds since
# the epoch, and a version tag. Unknown fields are None. DuckDB caches a file's contents
# across queries only when it has a modification time or a version tag.
Entry = tuple[int, int | None, int | None, str | None]

# Keys that fsspec implementations report a modification time under. "created" is left out:
# a file overwritten in place keeps it on some filesystems, which would serve stale cached bytes.
_MTIME_KEYS = ("mtime", "LastModified", "last_modified", "updated", "modified")
_VERSION_KEYS = ("ETag", "etag", "md5Hash", "generation", "VersionId", "version_id")


class FileSystemLike(Protocol):
    """The part of ``fsspec.AbstractFileSystem`` the adapter uses."""

    protocol: str | tuple[str, ...]

    def info(self, path: str, **kwargs: Any) -> dict[str, Any]: ...
    def ls(self, path: str, detail: bool = ..., **kwargs: Any) -> Any: ...
    def glob(self, path: str, **kwargs: Any) -> Any: ...
    def cat_file(
        self, path: str, start: int | None = ..., end: int | None = ..., **kwargs: Any
    ) -> bytes: ...
    def open(self, path: str, mode: str = ..., **kwargs: Any) -> Any: ...
    def exists(self, path: str, **kwargs: Any) -> bool: ...
    def rm_file(self, path: str) -> None: ...
    def rm(self, path: str, recursive: bool = ..., **kwargs: Any) -> None: ...
    def makedirs(self, path: str, exist_ok: bool = ...) -> None: ...
    def mv(self, path1: str, path2: str, **kwargs: Any) -> None: ...


def _micros(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, _dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=_dt.UTC)
        return int(value.timestamp() * 1_000_000)
    if isinstance(value, (int, float)):
        return int(value * 1_000_000)
    if isinstance(value, str):
        try:
            return _micros(_dt.datetime.fromisoformat(value))
        except ValueError:
            return None
    return None


def _entry(info: Mapping[str, Any]) -> Entry:
    kind = info.get("type")
    if kind == "directory":
        type_ = DIRECTORY
    elif kind in ("file", None):
        type_ = REGULAR
    else:
        type_ = OTHER
    size = info.get("size")
    mtime = next(
        (m for k in _MTIME_KEYS if (m := _micros(info.get(k))) is not None),
        None,
    )
    version = next((str(info[k]) for k in _VERSION_KEYS if info.get(k) is not None), None)
    return (type_, int(size) if size is not None else None, mtime, version)


def _scheme(path: str) -> str:
    head, sep, _ = path.partition("://")
    return head + sep if sep else ""


def _with_scheme(scheme: str, path: str) -> str:
    # fsspec strips the protocol from what it returns, and DuckDB opens a match as it is
    # given, so the match must carry the scheme this file system claims.
    if not scheme or path.startswith(scheme):
        return path
    return scheme + path


class FsspecAdapter:
    """What the file system's callbacks call, for one fsspec filesystem.

    DuckDB passes paths with the scheme it matched. A scheme that is not one of the
    filesystem's own protocols is an alias, which becomes the filesystem's first protocol.
    """

    __slots__ = ("_aliases", "fs")

    def __init__(self, fs: FileSystemLike, aliases: Mapping[str, str] | None = None) -> None:
        self.fs = fs
        self._aliases = dict(aliases or {})

    def _path(self, path: str) -> str:
        scheme = _scheme(path)
        target = self._aliases.get(scheme)
        if target is None:
            return path
        return target + path[len(scheme) :]

    def info(self, path: str) -> Entry | None:
        """None when the path does not exist."""
        try:
            return _entry(self.fs.info(self._path(path)))
        except FileNotFoundError:
            return None

    def ls(self, path: str) -> list[tuple[str, int, int | None, int | None, str | None]]:
        """The entries directly inside ``path``, by name."""
        out = []
        for info in self.fs.ls(self._path(path), detail=True):
            name = str(info["name"]).rstrip("/").rsplit("/", 1)[-1]
            out.append((name, *_entry(info)))
        return out

    def glob(self, pattern: str) -> list[tuple[str, int | None, int | None, str | None]]:
        """The files ``pattern`` matches, in order, as full paths with what is known of them.

        DuckDB passes every path it reads through here, so a path without a wildcard names
        itself, as written.
        """
        if not any(c in pattern for c in "*?["):
            entry = self.info(pattern)
            if entry is None or entry[0] == DIRECTORY:
                return []
            return [(pattern, *entry[1:])]
        target = self._path(pattern)
        matches = self.fs.glob(target, detail=True)
        items: Iterable[tuple[str, Mapping[str, Any]]]
        if isinstance(matches, Mapping):
            items = matches.items()
        else:  # an implementation that ignores ``detail``
            items = ((path, {}) for path in matches)
        scheme = _scheme(pattern)
        # fsspec roots some filesystems at "/" (memory://a is /a), which the user did not write.
        rest = pattern[len(scheme) :]
        strip = getattr(self.fs, "_strip_protocol", None)
        drop_root = (
            strip is not None and str(strip(target)).startswith("/") and not rest.startswith("/")
        )
        out = []
        for path, info in sorted(items, key=lambda item: item[0]):
            type_, size, mtime, version = _entry(info)
            if type_ == DIRECTORY:
                continue
            path = str(path)
            if drop_root and path.startswith("/"):
                path = path[1:]
            out.append((_with_scheme(scheme, path), size, mtime, version))
        return out

    def read(self, path: str, start: int, end: int) -> bytes:
        """Bytes ``[start, end)``, fewer at the end of the file."""
        return self.fs.cat_file(self._path(path), start=start, end=end)

    def open_write(
        self, path: str, create: bool, truncate: bool, append: bool, exclusive: bool
    ) -> tuple[Any, int]:
        """Return a forward writer and the initial size seen by DuckDB."""
        target = self._path(path)
        if exclusive:
            # Delegate exclusivity to the backend. An existence check races other writers.
            return self.fs.open(target, "xb"), 0
        if truncate:
            return self.fs.open(target, "wb"), 0
        if create and append:
            writer = self.fs.open(target, "ab")
        else:
            # WRITE alone requires an existing file. CREATE preserves an existing tail.
            try:
                writer = self.fs.open(target, "r+b")
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    return self.fs.open(target, "xb"), 0
                except FileExistsError:
                    writer = self.fs.open(target, "r+b")
        try:
            if create and append:
                return writer, writer.tell()
            writer.seek(0, 2)
            size = writer.tell()
            if not append:
                writer.seek(0)
            return writer, size
        except BaseException:
            writer.close()
            raise

    @staticmethod
    def abort(file: Any) -> None:
        """Abandons a written file without publishing it, where the file can."""
        discard = getattr(file, "discard", None)
        if discard is not None:
            discard()
        else:
            file.close()

    def rm_file(self, path: str) -> None:
        self.fs.rm_file(self._path(path))

    def makedirs(self, path: str) -> None:
        self.fs.makedirs(self._path(path), exist_ok=True)

    def rm_dir(self, path: str) -> None:
        target = self._path(path)
        if not self.fs.exists(target):
            raise FileNotFoundError(path)
        self.fs.rm(target, recursive=True)

    def mv(self, source: str, target: str) -> None:
        self.fs.mv(self._path(source), self._path(target))


def adapt(
    fs: FileSystemLike, protocols: str | Iterable[str] | None
) -> tuple[str, list[str], FsspecAdapter]:
    """The name, the path prefixes and the adapter that register ``fs``."""
    own = getattr(fs, "protocol", None)
    own = (own,) if isinstance(own, str) else tuple(own or ())
    if protocols is None:
        protocols = own
        if not protocols:
            raise ValueError("ducky: the filesystem has no protocol; pass protocols=")
    if isinstance(protocols, str):
        protocols = (protocols,)
    names = []
    for protocol in protocols:
        if not isinstance(protocol, str):
            raise TypeError(f"ducky: a protocol must be a str, not {type(protocol).__name__}")
        protocol = protocol.removesuffix("://")
        if not protocol:
            raise ValueError("ducky: a protocol must not be empty")
        if protocol not in names:
            names.append(protocol)
    if not names:
        raise ValueError("ducky: register_filesystem needs at least one protocol")
    # A protocol of the user's own names the filesystem's first one, or none at all.
    target = own[0] + "://" if own else ""
    aliases = {p + "://": target for p in names if p not in own}
    return "fsspec:" + "+".join(names), [p + "://" for p in names], FsspecAdapter(fs, aliases)
