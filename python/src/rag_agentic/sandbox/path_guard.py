"""Policy-backed file access for trusted sandbox tools.

Ported from ``internal/localsandbox/core/pathguard*.go``. POSIX operations
walk directory descriptors with ``O_NOFOLLOW`` so a replaced symlink cannot
redirect an approved operation. Windows uses the component checks available
to Python's standard library, matching the Go fallback's best-effort limit.

Adapted from Tencent/WeKnora (MIT):
https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/pathguard.go
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
import stat

from rag_agentic.sandbox.policy import Policy, path_under, same_path


class PathDeniedError(PermissionError):
    """A path is outside the permitted workspace or crosses a symlink."""

    def __init__(self, path: str = "") -> None:
        message = "localsandbox: path is outside the permitted workspace"
        if path:
            message += f": {path!r}"
        super().__init__(message)


class PathGuard:
    """Enforce the filesystem portion of a sandbox :class:`Policy`."""

    def __init__(self, policy: Policy) -> None:
        self._writable = [root.clone() for root in policy.writable_roots]
        self._writable_files = list(policy.writable_files)
        self._readable = list(policy.readable_roots)
        self._deny_read = list(policy.deny_read)

    def check_write(self, path: str) -> str:
        resolved = self._resolve(path)
        if self._denied(resolved) or self._read_only(resolved):
            raise PathDeniedError(path)
        if self._writable_file(resolved) or any(
            path_under(resolved, root.path) for root in self._writable
        ):
            return resolved
        raise PathDeniedError(path)

    def check_read(self, path: str) -> str:
        resolved = self._resolve(path)
        if self._denied(resolved):
            raise PathDeniedError(path)
        if self._writable_file(resolved) or any(
            path_under(resolved, root.path) for root in self._writable
        ) or any(path_under(resolved, root) for root in self._readable):
            return resolved
        raise PathDeniedError(path)

    def grant_write_path(self, grant_path: str, target: str) -> tuple[str, bool]:
        try:
            resolved = self._resolve(target)
        except (OSError, PathDeniedError):
            return target, same_path(target, grant_path)
        if same_path(resolved, grant_path):
            return grant_path, True
        return target, False

    def write_file(self, path: str, data: bytes, mode: int = 0o666) -> None:
        root, relative = self._allow_write(path)
        if relative == ".":
            raise PathDeniedError(path)
        fd = self._walk_open(root, relative, write=True, flags=os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode=mode)
        try:
            with os.fdopen(fd, "wb", closefd=True) as stream:
                stream.write(data)
        except BaseException:
            # fdopen owns the descriptor once constructed.
            raise

    def read_file(self, path: str) -> bytes:
        root, relative = self._allow_read(path)
        fd = self._walk_open(root, relative, write=False, flags=os.O_RDONLY)
        with os.fdopen(fd, "rb", closefd=True) as stream:
            return stream.read()

    def mkdir_all(self, path: str, mode: int = 0o777) -> None:
        root, relative = self._allow_write(path)
        if relative == ".":
            return
        fd = self._walk_open(root, relative, write=True, flags=os.O_RDONLY | getattr(os, "O_DIRECTORY", 0), mode=mode, make_dirs=True, expect_directory=True)
        os.close(fd)

    def lstat(self, path: str) -> os.stat_result:
        root, relative = self._allow_read(path)
        if relative == ".":
            info = os.lstat(root)
            if stat.S_ISLNK(info.st_mode):
                raise PathDeniedError(path)
            return info
        parent, _, name = relative.rpartition(os.sep)
        parent_fd = self._walk_open(root, parent or ".", write=False, flags=os.O_RDONLY | getattr(os, "O_DIRECTORY", 0), expect_directory=True)
        try:
            if os.open in os.supports_dir_fd:
                return os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            return os.lstat(os.path.join(root, relative))
        finally:
            os.close(parent_fd)

    def check_dir(self, path: str) -> str:
        root, relative = self._allow_dir(path)
        fd = self._walk_open(root, relative, write=False, flags=os.O_RDONLY | getattr(os, "O_DIRECTORY", 0), expect_directory=True)
        os.close(fd)
        return root if relative == "." else os.path.join(root, relative)

    def _allow_write(self, path: str) -> tuple[str, str]:
        path = _clean_absolute(path)
        if self._denied(path) or self._read_only(path):
            raise PathDeniedError(path)
        if self._writable_file(path):
            return os.path.dirname(path), os.path.basename(path)
        for root in self._writable:
            if path_under(path, root.path):
                return root.path, _relative_inside(root.path, path)
        raise PathDeniedError(path)

    def _allow_read(self, path: str) -> tuple[str, str]:
        path = _clean_absolute(path)
        if self._denied(path):
            raise PathDeniedError(path)
        if self._writable_file(path):
            return os.path.dirname(path), os.path.basename(path)
        for root in [*(item.path for item in self._writable), *self._readable]:
            if path_under(path, root):
                return root, _relative_inside(root, path)
        raise PathDeniedError(path)

    def _allow_dir(self, path: str) -> tuple[str, str]:
        path = _clean_absolute(path)
        if self._denied(path):
            raise PathDeniedError(path)
        for root in self._writable:
            if path_under(path, root.path):
                return root.path, _relative_inside(root.path, path)
        raise PathDeniedError(path)

    def _denied(self, path: str) -> bool:
        return any(path_under(path, denied) for denied in self._deny_read)

    def _read_only(self, path: str) -> bool:
        for root in self._writable:
            if any(path_under(path, carveout) for carveout in root.read_only_subpaths):
                return True
            if not (root.protect_git_dirs or root.protect_bare_git_dirs) or not path_under(path, root.path):
                continue
            try:
                parts = Path(os.path.relpath(path, root.path)).parts
            except ValueError:
                continue
            if root.protect_git_dirs and any(part.casefold() == ".git" for part in parts):
                return True
            if root.protect_bare_git_dirs:
                for index, part in enumerate(parts[:-1]):
                    if part.casefold().endswith(".git") and parts[index + 1].casefold() in {"hooks", "config"}:
                        return True
        return False

    def _writable_file(self, path: str) -> bool:
        return any(same_path(path, file) for file in self._writable_files)

    def _resolve(self, path: str) -> str:
        if not path or not os.path.isabs(path):
            raise PathDeniedError(path)
        current = os.path.normpath(path)
        remainder: list[str] = []
        while True:
            try:
                resolved = os.path.realpath(current, strict=True)
                return os.path.normpath(os.path.join(resolved, *reversed(remainder)))
            except FileNotFoundError:
                parent, name = os.path.split(current)
                if not parent or parent == current:
                    raise PathDeniedError(path) from None
                if name:
                    remainder.append(name)
                current = parent
            except OSError as exc:
                raise PathDeniedError(path) from exc

    def _walk_open(self, root: str, relative: str, *, write: bool, flags: int, mode: int = 0, make_dirs: bool = False, expect_directory: bool = False) -> int:
        parts = _relative_parts(relative)
        if os.open not in os.supports_dir_fd:
            return self._fallback_open(root, parts, flags, mode, make_dirs, expect_directory)
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        directory = getattr(os, "O_DIRECTORY", 0)
        cloexec = getattr(os, "O_CLOEXEC", 0)
        try:
            current_fd = os.open(root, os.O_RDONLY | directory | nofollow | cloexec)
        except OSError as exc:
            raise _map_walk_error(root, exc) from exc
        if not parts:
            if not write and not (flags & directory):
                os.close(current_fd)
                try:
                    return os.open(root, flags | nofollow | cloexec)
                except OSError as exc:
                    raise _map_walk_error(root, exc) from exc
            return current_fd
        try:
            for index, part in enumerate(parts):
                final = index == len(parts) - 1
                if make_dirs and (not final or expect_directory or flags & directory):
                    try:
                        os.mkdir(part, mode if final else 0o755, dir_fd=current_fd)
                    except FileExistsError:
                        pass
                open_flags = (flags if final else os.O_RDONLY | directory) | nofollow | cloexec
                try:
                    next_fd = os.open(part, open_flags, mode, dir_fd=current_fd)
                except OSError as exc:
                    raise _map_walk_error(part, exc, current_fd) from exc
                os.close(current_fd)
                current_fd = next_fd
            return current_fd
        except BaseException:
            try:
                os.close(current_fd)
            except OSError:
                pass
            raise

    def _fallback_open(self, root: str, parts: list[str], flags: int, mode: int, make_dirs: bool, expect_directory: bool) -> int:
        current = root
        _reject_symlink(root)
        for index, part in enumerate(parts):
            current = os.path.join(current, part)
            final = index == len(parts) - 1
            if make_dirs and (not final or expect_directory or flags & getattr(os, "O_DIRECTORY", 0)):
                try:
                    os.mkdir(current, mode if final else 0o755)
                except FileExistsError:
                    pass
            if not final or expect_directory or flags & getattr(os, "O_DIRECTORY", 0):
                _reject_symlink(current)
        if parts and not (expect_directory or flags & getattr(os, "O_DIRECTORY", 0)):
            try:
                _reject_symlink(current)
            except FileNotFoundError:
                pass
        if expect_directory and not getattr(os, "O_DIRECTORY", 0):
            if not os.path.isdir(current):
                raise NotADirectoryError(current)
            # Windows cannot open directory handles through os.open. The
            # descriptor is only a lifetime token in these callers; path
            # validation above is the same best-effort check as Go's fallback.
            return os.open(os.devnull, os.O_RDONLY)
        try:
            return os.open(current, flags | getattr(os, "O_NOFOLLOW", 0), mode)
        except OSError as exc:
            raise _map_walk_error(current, exc) from exc


def _clean_absolute(path: str) -> str:
    if not path or not os.path.isabs(path):
        raise PathDeniedError(path)
    return os.path.normpath(path)


def _relative_inside(root: str, path: str) -> str:
    relative = os.path.relpath(path, root)
    if relative == ".":
        return relative
    if relative == ".." or relative.startswith(".." + os.sep):
        raise PathDeniedError(path)
    return relative


def _relative_parts(relative: str) -> list[str]:
    if relative in {"", "."}:
        return []
    parts = relative.split(os.sep)
    if any(part in {"", ".", ".."} for part in parts):
        raise PathDeniedError(relative)
    return parts


def _reject_symlink(path: str) -> None:
    try:
        if stat.S_ISLNK(os.lstat(path).st_mode):
            raise PathDeniedError(path)
    except FileNotFoundError:
        raise


def _map_walk_error(path: str, error: OSError, parent_fd: int | None = None) -> OSError:
    if error.errno == errno.ELOOP:
        return PathDeniedError(path)
    if parent_fd is not None:
        try:
            if stat.S_ISLNK(os.stat(path, dir_fd=parent_fd, follow_symlinks=False).st_mode):
                return PathDeniedError(path)
        except OSError:
            pass
    else:
        try:
            if stat.S_ISLNK(os.lstat(path).st_mode):
                return PathDeniedError(path)
        except OSError:
            pass
    return error
