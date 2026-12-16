"""Check that the built wheel and sdist carry exactly the package.

Usage: python tools/check-package-contents.py DIST_DIR

Refuses a wheel without py.typed, a wheel or sdist that carries anything outside the
package (tests, fake CLIs, workflows), and any declared runtime dependency.
"""

from __future__ import annotations

import pathlib
import sys
import tarfile
import zipfile

import tomllib


def main(argv: list[str]) -> int:
    dist = pathlib.Path(argv[1] if len(argv) > 1 else "dist")
    problems: list[str] = []

    wheels = sorted(dist.glob("*.whl"))
    sdists = sorted(dist.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sdists) != 1:
        print(f"expected one wheel and one sdist in {dist}", file=sys.stderr)
        return 1

    names = zipfile.ZipFile(wheels[0]).namelist()
    if "prism_acp/py.typed" not in names:
        problems.append("py.typed is missing from the wheel")
    # The Claude permission hook is read from the installed package and installed into each session; without it no
    # session with permission prompts can start.
    if "prism_acp/claude/approval_hook.py" not in names:
        problems.append("the Claude approval hook is missing from the wheel")
    for name in names:
        top = name.split("/", 1)[0]
        if top != "prism_acp" and not top.endswith(".dist-info"):
            problems.append(f"wheel carries a file outside the package: {name}")
        if "/tests/" in name or name.endswith(".pyc"):
            problems.append(f"wheel carries a test or bytecode file: {name}")

    with tarfile.open(sdists[0]) as archive:
        members = archive.getnames()
    allowed = ("src/prism_acp/", "README.md", "LICENSE", "pyproject.toml", "PKG-INFO", ".gitignore")
    for member in members:
        inner = member.split("/", 1)[1] if "/" in member else ""
        if inner and not (inner.startswith(allowed[0]) or inner in allowed[1:]):
            problems.append(f"sdist carries a file outside the package: {inner}")

    declared = tomllib.loads(pathlib.Path("pyproject.toml").read_text(encoding="utf-8"))
    if declared["project"]["dependencies"]:
        problems.append(f"unexpected runtime dependencies: {declared['project']['dependencies']}")

    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    print(f"Package contents look right: {len(names)} wheel entries, {len(members)} sdist entries.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
