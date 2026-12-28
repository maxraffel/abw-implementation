"""Package and verify raw bundles using only the standard library."""

import argparse
import hashlib
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from .bundle import read_bundle

FILES = {"manifest.json", "events.jsonl"}
OPTIONAL = {"source.tar.gz"}


def allowed_file(name):
    path = PurePosixPath(name)
    return (
        name == path.as_posix() and not path.is_absolute()
        and ".." not in path.parts
        and (name in FILES | OPTIONAL
             or (len(path.parts) > 1 and path.parts[0] == "private")
             or (len(path.parts) > 2 and path.parts[0] == "parents" and path.name in FILES))
    )


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(bundle, archive):
    bundle, archive = Path(bundle), Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    checksum = Path(f"{archive}.sha256")
    if archive.exists() or checksum.exists():
        raise FileExistsError(archive)
    files = set(FILES)
    parents = bundle / "parents"
    if parents.is_symlink():
        raise ValueError("Parent bundle directory must not be a symlink")
    for path in parents.rglob("*"):
        if path.is_symlink():
            raise ValueError("Parent bundle files must not be symlinks")
        if path.is_file() and path.name in FILES:
            files.add(path.relative_to(bundle).as_posix())
    with tempfile.TemporaryDirectory(dir=archive.parent) as scratch:
        temp = Path(scratch) / "archive"
        with tarfile.open(temp, "w:gz") as output:
            for name in sorted(files):
                output.add(bundle / name, arcname=name, recursive=False)
        checksum_temp = Path(scratch) / "checksum"
        checksum_temp.write_text(digest(temp) + "\n", encoding="ascii")
        checksum_temp.chmod(0o600)
        temp.chmod(0o600)
        temp.rename(archive)
        checksum_temp.rename(checksum)
    return checksum


def unpack(archive, output):
    archive, output = Path(archive), Path(output)
    expected = Path(f"{archive}.sha256").read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", expected) or digest(archive) != expected:
        raise ValueError("Archive SHA-256 verification failed")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "bundle"
        staging.mkdir(mode=0o700)
        with tarfile.open(archive, "r:gz") as package:
            names = set()
            for member in package:
                if (
                    not member.isfile()
                    or not allowed_file(member.name)
                    or member.name in names
                ):
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                names.add(member.name)
                target_path = staging / member.name
                target_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                # Recursive mkdir only applies its mode to the final directory.
                for parent in target_path.parents:
                    if parent == staging:
                        break
                    parent.chmod(0o700)
                with (
                    package.extractfile(member) as source,
                    target_path.open("xb") as target,
                ):
                    shutil.copyfileobj(source, target)
                target_path.chmod(0o600)
            if not FILES <= names:
                raise ValueError("Archive is missing required bundle files")
        manifest, _, _ = read_bundle(staging)
        source_sha = manifest.get("source", {}).get("snapshot_sha256")
        if "source.tar.gz" in names and digest(staging / "source.tar.gz") != source_sha:
            raise ValueError("Source snapshot SHA-256 verification failed")
        staging.rename(output)
    return output


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("pack", "unpack"))
    cli.add_argument("input", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.command == "pack":
        read_bundle(args.input)
        pack(args.input, args.output)
    else:
        unpack(args.input, args.output)


if __name__ == "__main__":
    main()
