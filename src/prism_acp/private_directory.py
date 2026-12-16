"""A directory only this process's user can read, made BEFORE a credential is written into it.

On Windows a file mode means nothing, so inherited grants are removed and the current identity alone is granted
access. Admission inspects ownership and permissions only, never stored credentials. This is prism-acp 0.2.0's
``PrivateDirectory``: the Windows check runs the SAME PowerShell script, byte for byte, so the three languages admit
exactly the same directories. Errors carry no path, key, OS diagnostic or previous exception.
"""

from __future__ import annotations

import base64
import os
import secrets
import stat
import subprocess
import sys
import tempfile
import time

from . import env as child_env

MAX_DEPTH = 16
MAX_ENTRIES = 16384
VERIFY_SECONDS = 30.0
#: What the Windows check prints, and the only output that admits a directory.
PROOF = "private-directory-v1"
_REASONS = ("depth_limit", "entry_limit", "time_limit")


class DirectoryProtectionError(RuntimeError):
    """Structural refusal only: no path, key, OS diagnostic or unsafe previous exception."""

    kind = "unsafe_directory"

    def __init__(self, credential_home: bool = False, reason: str = "permissions") -> None:
        self.reason = reason if reason in _REASONS else "permissions"
        prefix = "credentials.home" if credential_home else "Private directory"
        if self.reason == "depth_limit":
            message = (
                f"{prefix} verification exceeded the depth limit. Reduce the tree to the documented limits or "
                "choose a new app-owned home before retrying."
            )
        elif self.reason == "entry_limit":
            message = (
                f"{prefix} verification exceeded the entry count limit of 16,384. Prune old app-owned "
                "session/log files, or use a fresh app-owned home before retrying."
            )
        elif self.reason == "time_limit":
            message = (
                f"{prefix} verification reached the time limit. Use a smaller app-owned home before retrying; "
                "no entries were skipped or trusted."
            )
        else:
            message = (
                f"{prefix} is not verifiably private. Reset this folder's permissions using the documented "
                "chmod/icacls commands, or choose a new app-owned directory. Restore current-user ownership and "
                "owner-only access before retrying."
            )
        super().__init__(message)


class DirectoryCleanupError(RuntimeError):
    """A newly created directory could not be removed after protection failed."""

    kind = "cleanup_failed"

    def __init__(self) -> None:
        super().__init__(
            "Private directory cleanup failed. Inspect and remove the app-created directory using its trusted "
            "path, then choose a new private directory before retrying."
        )


def create(prefix: str) -> str:
    """A new private directory under the system temp directory. Removed again if it cannot be made private."""
    directory = os.path.join(tempfile.gettempdir(), prefix + secrets.token_hex(6))
    try:
        os.mkdir(directory, 0o700)
    except OSError:
        raise RuntimeError("failed to create a private temporary directory") from None
    try:
        protect(directory)
        assert_protected(directory)
    except BaseException as error:
        try:
            os.rmdir(directory)
        except OSError:
            raise DirectoryCleanupError() from None
        if isinstance(error, DirectoryProtectionError):
            raise
        raise DirectoryProtectionError() from None
    return directory


def protect(directory: str) -> None:
    """Restrict a newly-created host-chosen directory BEFORE the native CLI can write credentials into it."""
    try:
        if (
            os.path.islink(directory)
            or not os.path.isdir(directory)
            or _is_reparse_point(directory)
        ):
            raise DirectoryProtectionError()
        if sys.platform == "win32":
            _windows_permissions(directory, True, time.monotonic() + VERIFY_SECONDS)
        else:
            os.chmod(directory, 0o700)
    except DirectoryProtectionError:
        raise
    except Exception:  # noqa: BLE001  (fail closed with no OS diagnostic)
        raise DirectoryProtectionError() from None


def assert_protected(directory: str) -> None:
    """Query only. Existing caller-owned directories are never chmodded or re-ACL'd here."""
    try:
        deadline = time.monotonic() + VERIFY_SECONDS
        try:
            status = os.lstat(directory)
        except OSError:
            raise DirectoryProtectionError() from None
        if (
            not stat.S_ISDIR(status.st_mode)
            or os.path.islink(directory)
            or _is_reparse_point(directory)
        ):
            raise DirectoryProtectionError()
        if sys.platform == "win32":
            _windows_permissions(directory, False, deadline)
        else:
            tool = "/usr/bin/id" if os.access("/usr/bin/id", os.X_OK) else "/bin/id"
            code, output = _run([tool, "-u"], child_env.build(os.environ).env, deadline)
            effective = output.strip()
            if code != 0:
                raise DirectoryProtectionError()
            if (
                not (effective.isascii() and effective.isdigit())
                or str(int(effective)) != effective
            ):
                raise DirectoryProtectionError()
            _verify_posix_node(directory, int(effective), 0, [0], deadline)
    except DirectoryProtectionError:
        raise
    except Exception:  # noqa: BLE001  (fail closed with no OS diagnostic)
        raise DirectoryProtectionError() from None


def remove(directory: str, *files: str) -> bool:
    """Remove the files named and then the directory. False when something could not be removed."""
    ok = True
    for file in files:
        if os.path.isfile(file):
            try:
                os.unlink(file)
            except OSError:
                ok = False
    if os.path.isdir(directory):
        try:
            os.rmdir(directory)
        except OSError:
            ok = False
    return ok


def _is_reparse_point(path: str) -> bool:
    # A Windows junction is not a symlink to os.path.islink on every Python this package supports (3.10).
    attributes = getattr(os.lstat(path), "st_file_attributes", 0)
    return bool(attributes & 0x400)


def _verify_posix_node(
    path: str, owner: int, depth: int, entries: list[int], deadline: float
) -> None:
    """Metadata only: directory enumeration and lstat never open file contents or follow links."""
    if time.monotonic() >= deadline:
        raise DirectoryProtectionError(reason="time_limit")
    if depth > MAX_DEPTH:
        raise DirectoryProtectionError(reason="depth_limit")
    if depth > 0:
        entries[0] += 1
        if entries[0] > MAX_ENTRIES:
            raise DirectoryProtectionError(reason="entry_limit")
    try:
        status = os.lstat(path)
    except OSError:
        raise DirectoryProtectionError() from None
    if status.st_uid != owner or (status.st_mode & 0o7077) != 0:
        raise DirectoryProtectionError()
    kind = stat.S_IFMT(status.st_mode)
    if kind not in (stat.S_IFDIR, stat.S_IFREG) or (
        depth == 0 and (kind != stat.S_IFDIR or (status.st_mode & 0o7777) != 0o700)
    ):
        raise DirectoryProtectionError()
    if kind == stat.S_IFDIR:
        try:
            names = os.listdir(path)
        except OSError:
            raise DirectoryProtectionError() from None
        for name in names:
            _verify_posix_node(os.path.join(path, name), owner, depth + 1, entries, deadline)


# Readable source, encoded at runtime. No path or key is interpolated into this script. It is prism-acp 0.2.0's
# WINDOWS_PERMISSION_SCRIPT exactly (PHP's nowdoc strips the 8-space indent; so does this literal's layout).
WINDOWS_PERMISSION_SCRIPT = r"""$PSModuleAutoLoadingPreference = 'None'
$env:PSModulePath = ''
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
try {
    $path = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($env:PRISM_ACP_DIRECTORY_DATA))
    $attributes = [IO.File]::GetAttributes($path)
    if (($attributes -band [IO.FileAttributes]::Directory) -eq 0 -or ($attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { exit 1 }
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $sid = $identity.User
    if ($null -eq $sid) { exit 1 }
    $administrators = [Security.Principal.SecurityIdentifier]::new('S-1-5-32-544')
    $principal = [Security.Principal.WindowsPrincipal]::new($identity)
    $owners = @($sid.Value)
    if ($identity.Groups.Contains($administrators) -and $principal.IsInRole($administrators)) { $owners += $administrators.Value }
    $maxDepth = [int]$env:PRISM_ACP_DIRECTORY_DEPTH
    $maxEntries = [int]$env:PRISM_ACP_DIRECTORY_ENTRIES
    if ($maxDepth -lt 1 -or $maxEntries -lt 1) { exit 1 }
    if ($env:PRISM_ACP_DIRECTORY_MODE -ceq 'protect') {
        $acl = [Security.AccessControl.DirectorySecurity]::new()
        # Persist Access only. Rewriting even the same owner requires WRITE_OWNER.
        $acl.SetAccessRuleProtection($true, $false)
        $rule = [Security.AccessControl.FileSystemAccessRule]::new($sid, [Security.AccessControl.FileSystemRights]::FullControl, [Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit', [Security.AccessControl.PropagationFlags]::None, [Security.AccessControl.AccessControlType]::Allow)
        $acl.AddAccessRule($rule)
        [IO.Directory]::SetAccessControl($path, $acl)
    } elseif ($env:PRISM_ACP_DIRECTORY_MODE -cne 'verify') { exit 1 }
    $allowed = @($sid.Value, 'S-1-5-18', 'S-1-5-32-544')
    $script:privateEntries = 0
    function Assert-PrivateNode([string]$node, [int]$depth) {
        if ($depth -gt $maxDepth) { throw 'depth-limit' }
        if ($depth -gt 0) {
            $script:privateEntries++
            if ($script:privateEntries -gt $maxEntries) { throw 'entry-limit' }
        }
        $attributes = [IO.File]::GetAttributes($node)
        if (($attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) { throw 'unsafe-directory' }
        $directory = ($attributes -band [IO.FileAttributes]::Directory) -ne 0
        if ($depth -eq 0 -and -not $directory) { throw 'unsafe-directory' }
        $sections = [Security.AccessControl.AccessControlSections]::Access -bor [Security.AccessControl.AccessControlSections]::Owner
        $verified = if ($directory) { [IO.Directory]::GetAccessControl($node, $sections) } else { [IO.File]::GetAccessControl($node, $sections) }
        if ($owners -cnotcontains $verified.GetOwner([Security.Principal.SecurityIdentifier]).Value) { throw 'unsafe-directory' }
        $ownerFullControl = $false
        foreach ($r in $verified.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
            if ($r.AccessControlType -eq [Security.AccessControl.AccessControlType]::Allow) {
                if ($allowed -cnotcontains $r.IdentityReference.Value) { throw 'unsafe-directory' }
                if ($r.IdentityReference.Value -ceq $sid.Value -and ($r.FileSystemRights -band [Security.AccessControl.FileSystemRights]::FullControl) -eq [Security.AccessControl.FileSystemRights]::FullControl -and $r.PropagationFlags -eq [Security.AccessControl.PropagationFlags]::None) { $ownerFullControl = $true }
            } elseif ($depth -eq 0) { throw 'unsafe-directory' }
        }
        if ($depth -eq 0 -and (-not $verified.AreAccessRulesProtected -or -not $ownerFullControl)) { throw 'unsafe-directory' }
        if ($directory) {
            $children = [IO.Directory]::EnumerateFileSystemEntries($node).GetEnumerator()
            try {
                while ($children.MoveNext()) { Assert-PrivateNode $children.Current ($depth + 1) }
            } finally { $children.Dispose() }
        }
    }
    Assert-PrivateNode $path 0
    [Console]::Out.Write('private-directory-v1')
    exit 0
} catch {
    if ($_.Exception.Message -ceq 'depth-limit') { exit 2 }
    if ($_.Exception.Message -ceq 'entry-limit') { exit 3 }
    exit 1
}"""


def _windows_permissions(directory: str, protect_it: bool, deadline: float) -> None:
    system32 = (os.environ.get("SystemRoot") or "C:\\Windows") + "\\System32"
    environment = child_env.build(
        os.environ,
        (),
        {
            "PSModulePath": "",
            "PRISM_ACP_DIRECTORY_DATA": base64.b64encode(directory.encode("utf-8")).decode("ascii"),
            "PRISM_ACP_DIRECTORY_MODE": "protect" if protect_it else "verify",
            "PRISM_ACP_DIRECTORY_DEPTH": str(MAX_DEPTH),
            "PRISM_ACP_DIRECTORY_ENTRIES": str(MAX_ENTRIES),
        },
    ).env
    encoded = base64.b64encode(WINDOWS_PERMISSION_SCRIPT.encode("utf-16-le")).decode("ascii")
    powershell = system32 + "\\WindowsPowerShell\\v1.0\\powershell.exe"
    code, output = _run(
        [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        environment,
        deadline,
    )
    if code in (2, 3):
        raise DirectoryProtectionError(reason="depth_limit" if code == 2 else "entry_limit")
    if code != 0 or output != PROOF:
        raise DirectoryProtectionError()


def _run(command: list[str], environment: dict[str, str], deadline: float) -> tuple[int, str]:
    """Run a fixed tool with no shell, stdin and stderr to the null device, and stdout bounded below 256 bytes."""
    if time.monotonic() >= deadline:
        raise DirectoryProtectionError(reason="time_limit")
    try:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
            shell=False,
        )
    except OSError:
        raise DirectoryProtectionError() from None
    assert process.stdout is not None
    try:
        remaining = deadline - time.monotonic()
        try:
            code = process.wait(timeout=max(remaining, 0.0))
        except subprocess.TimeoutExpired:
            raise DirectoryProtectionError(reason="time_limit") from None
        if code < 0:
            raise DirectoryProtectionError()
        # These fixed tools emit only one bounded proof token or an effective UID.
        out = process.stdout.read(256)
        if len(out) >= 256:
            raise DirectoryProtectionError()
        try:
            text = out.decode("utf-8")
        except UnicodeDecodeError:
            raise DirectoryProtectionError() from None
        return code, text
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stdout.close()
