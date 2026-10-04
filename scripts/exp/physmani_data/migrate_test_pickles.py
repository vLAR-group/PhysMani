"""Copy trusted test data to a new directory with package-local pickle types.

No input is overwritten. The output root must not exist; a failed run is kept
for inspection and never resumed automatically. No archive/upload is performed.
Run with the physmani_bench package installed. Only low_dim_obs.pkl is changed;
other regular files are copied and SHA256 checked, not linked to the old data.
"""

import argparse
import collections
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.abc
import io
import json
import os
from pathlib import Path
import pickle
import pickletools
import shutil
import stat
import sys

import numpy as np

from physmani_bench.episode_types import LowDimObsDemo, LowDimObservation
from physmani_bench.io_utils import read_pkl


LOW_DIM = "low_dim_obs.pkl"
NEW_MODULE = "physmani_bench.episode_types"
OLD_MODULE = "utils.common_utils"


def pickle_globals(payload):
    """Resolve GLOBAL/STACK_GLOBAL without executing pickle instructions.

    Keep strings and memo references on a symbolic stack; other values are
    opaque. Reject external references that this audit cannot resolve.
    """
    unknown, mark = object(), object()
    stack, memo, references = [], {}, set()
    stream = io.BytesIO(payload)
    for op, arg, position in pickletools.genops(stream):
        name = op.name
        if name in ("PROTO", "FRAME"):
            continue
        if name == "MARK":
            stack.append(mark)
        elif name in ("UNICODE", "BINUNICODE", "SHORT_BINUNICODE",
                      "BINUNICODE8", "STRING", "BINSTRING", "SHORT_BINSTRING"):
            stack.append(arg)
        elif name in ("PUT", "BINPUT", "LONG_BINPUT"):
            memo[int(arg)] = stack[-1]
        elif name == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo[int(arg)])
        elif name == "DUP":
            stack.append(stack[-1])
        elif name in ("GLOBAL", "INST"):
            references.add(tuple(arg.split(" ", 1)))
            if name == "INST":
                index = len(stack) - 1 - stack[::-1].index(mark)
                del stack[index:]
            stack.append(unknown)
        elif name == "STACK_GLOBAL":
            symbol, module = stack.pop(), stack.pop()
            if not isinstance(module, str) or not isinstance(symbol, str):
                raise ValueError("Unresolved STACK_GLOBAL at %s" % position)
            references.add((module, symbol))
            stack.append(unknown)
        elif name in ("EXT1", "EXT2", "EXT4", "PERSID", "BINPERSID",
                      "NEXT_BUFFER"):
            raise ValueError("Unsupported external pickle reference: " + name)
        else:
            before = op.stack_before
            if pickletools.stackslice in before:
                index = len(stack) - 1 - stack[::-1].index(mark)
                del stack[index - before.index(pickletools.markobject):]
            elif before:
                del stack[-len(before):]
            stack.extend(mark if item is pickletools.markobject else unknown
                         for item in op.stack_after)
    if stream.read(1):
        raise ValueError("Trailing bytes after pickle STOP")
    return references


def assert_equal(old, new, field="demo"):
    """Compare every stored field, including dtype, shape and sequence order."""
    if type(old) is not type(new):
        raise ValueError("%s: type mismatch (%s / %s)" %
                         (field, type(old), type(new)))
    if isinstance(old, np.ndarray):
        if old.shape != new.shape or old.dtype != new.dtype:
            raise ValueError(field + ": array shape/dtype mismatch")
        if old.dtype.hasobject:
            for index in np.ndindex(old.shape):
                assert_equal(old[index], new[index], field + repr(index))
        elif not np.array_equal(old, new):
            raise ValueError(field + ": array values differ (np.array_equal)")
    elif isinstance(old, np.generic):
        if old.dtype != new.dtype or not np.array_equal(old, new):
            raise ValueError(field + ": numpy scalar differs")
    elif isinstance(old, dict):
        if list(old) != list(new):
            raise ValueError(field + ": dictionary keys/order differ")
        for key in old:
            assert_equal(old[key], new[key], "%s[%r]" % (field, key))
    elif isinstance(old, (list, tuple)):
        if len(old) != len(new):
            raise ValueError(field + ": sequence length differs")
        for index, (left, right) in enumerate(zip(old, new)):
            assert_equal(left, right, "%s[%d]" % (field, index))
    elif type(old) in (LowDimObsDemo, LowDimObservation):
        assert_equal(vars(old), vars(new), field + ".__dict__")
    elif old is None or type(old) in (bool, int, float, complex, str, bytes):
        if old != new:
            raise ValueError(field + ": scalar values differ")
    else:
        raise TypeError("%s: unsupported comparison type %s" % (field, type(old)))


@contextmanager
def without_legacy_imports():
    """Ordinary pickle.load must work while every utils import is denied."""
    def is_legacy(name):
        return name == "utils" or name.startswith("utils.")

    if any(is_legacy(name) for name in sys.modules):
        raise RuntimeError("Run in an environment without loaded utils modules")

    class RejectLegacy(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if is_legacy(fullname):
                raise ModuleNotFoundError("Legacy module forbidden: " + fullname)

    guard = RejectLegacy()
    sys.meta_path.insert(0, guard)
    try:
        yield
    finally:
        sys.meta_path.remove(guard)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert_episode(source, destination):
    payload = source.read_bytes()
    source_hash = hashlib.sha256(payload).hexdigest()
    old_globals = pickle_globals(payload)
    legacy = {(OLD_MODULE, "LowDimObsDemo"), (OLD_MODULE, "LowDimObservation")}
    if not legacy.issubset(old_globals):
        raise ValueError("Expected both legacy classes in " + str(source))
    unexpected = {ref for ref in old_globals
                  if ref not in legacy and ref[0] not in
                  ("numpy", "numpy.core.multiarray", "numpy._core.multiarray")}
    if unexpected:
        raise ValueError("Unexpected pickle globals: %r" % sorted(unexpected))
    with without_legacy_imports():
        old = read_pkl(source)
        if type(old) is not LowDimObsDemo or not all(
                type(obs) is LowDimObservation for obs in old._observations):
            raise ValueError("Unexpected demo/observation types in " + str(source))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            pickle.dump(old, stream, protocol=4)
        new_payload = destination.read_bytes()
        new_globals = pickle_globals(new_payload)
        expected = {(NEW_MODULE, "LowDimObsDemo"),
                    (NEW_MODULE, "LowDimObservation")}
        if new_globals != (old_globals - legacy) | expected:
            raise ValueError("Unexpected new globals in " + str(destination))
        with destination.open("rb") as stream:
            new = pickle.load(stream)
        if len(old) != len(new):
            raise ValueError("Frame count differs: " + str(destination))
        assert_equal(old, new, str(source))
    if sha256(source) != source_hash:
        raise ValueError("Source changed during conversion: " + str(source))
    return {"source_sha256": source_hash,
            "output_sha256": hashlib.sha256(new_payload).hexdigest(),
            "frames": len(old),
            "globals": ["%s.%s" % ref for ref in sorted(new_globals)]}


def entries(root):
    """Walk actual entries once; never descend through symlinks."""
    for base, directories, files in os.walk(root, followlinks=False):
        directories.sort()
        for name in sorted(directories + files):
            path = Path(base) / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                yield path, "link"
            elif stat.S_ISDIR(mode):
                yield path, "directory"
            elif stat.S_ISREG(mode):
                yield path, "file"
            else:
                raise ValueError("Unsupported filesystem entry: " + str(path))


def link_destination(path, source, aliases):
    """Map host/container source paths to a target inside the new test tree."""
    raw = Path(os.readlink(path))
    absolute = Path(os.path.normpath(str(raw if raw.is_absolute()
                                         else path.parent / raw)))
    for prefix in (source,) + tuple(aliases):
        try:
            relative = absolute.relative_to(prefix)
        except ValueError:
            continue
        target = (source / relative).resolve(strict=True)
        target.relative_to(source)  # Reject indirect escapes as well.
        return target.relative_to(source)
    raise ValueError("External/unmapped symlink: %s -> %s" % (path, raw))


def copy_checked(source, destination):
    digest = hashlib.sha256()
    with source.open("rb") as reader, destination.open("xb") as writer:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(block)
            writer.write(block)
    expected = digest.hexdigest()
    if sha256(destination) != expected:
        raise ValueError("Copy checksum mismatch: " + str(source))
    return expected


def migrate(source, output_root, aliases=(), expected_tasks=16,
            episodes_per_task=40):
    source = source.resolve(strict=True)
    output_root = output_root.absolute()
    if os.path.lexists(output_root):
        raise FileExistsError("Output already exists: " + str(output_root))
    output_root = output_root.resolve()
    if source == output_root or source in output_root.parents or output_root in source.parents:
        raise ValueError("Source and output roots must not overlap")
    aliases = tuple(Path(os.path.normpath(str(p))) for p in aliases)
    if not all(p.is_absolute() for p in aliases):
        raise ValueError("Source aliases must be absolute")

    episodes, links = [], {}
    counts, tasks = collections.Counter(), collections.Counter()
    total_bytes = 0
    for path, kind in entries(source):
        relative = path.relative_to(source)
        counts[kind] += 1
        if kind == "link":
            links[relative] = link_destination(path, source, aliases)
        elif kind == "file":
            total_bytes += path.stat().st_size
            if path.name == LOW_DIM:
                parts = relative.parts
                if len(parts) != 5 or parts[1:3] != ("all_variations", "episodes"):
                    raise ValueError("Unexpected low_dim path: " + str(relative))
                episodes.append(relative)
                tasks[parts[0]] += 1
    if len(tasks) != expected_tasks or any(n != episodes_per_task for n in tasks.values()):
        raise ValueError("Unexpected task/episode counts: %r" % dict(tasks))
    if shutil.disk_usage(output_root.parent).free < total_bytes * 1.1:
        raise OSError("Insufficient free space for an independent copy")

    output_root.mkdir()
    destination = output_root / "test"
    destination.mkdir()
    records = []
    print("Preflight: %d episodes, %d files, %d links, %d bytes" %
          (len(episodes), counts["file"], counts["link"], total_bytes), flush=True)
    for relative in episodes:
        record = convert_episode(source / relative, destination / relative)
        record["path"] = relative.as_posix()
        records.append(record)
        if len(records) % episodes_per_task == 0:
            print("Converted and validated %d/%d episodes" %
                  (len(records), len(episodes)), flush=True)

    copied, copied_bytes = 0, 0
    copy_manifest = hashlib.sha256()
    for path, kind in entries(source):
        relative = path.relative_to(source)
        target = destination / relative
        if kind == "directory":
            target.mkdir(exist_ok=True)
        elif kind == "link":
            current = link_destination(path, source, aliases)
            if current != links[relative]:
                raise ValueError("Source link changed: " + str(path))
            target.symlink_to(os.path.relpath(destination / current, target.parent))
        elif path.name != LOW_DIM:
            digest = copy_checked(path, target)
            copy_manifest.update((relative.as_posix() + "\0" + digest + "\n").encode())
            copied += 1
            copied_bytes += target.stat().st_size
            if copied % 10000 == 0:
                print("Copied and SHA256 checked %d files (%d bytes)" %
                      (copied, copied_bytes), flush=True)

    output_counts = collections.Counter(kind for _, kind in entries(destination))
    if output_counts != counts:
        raise ValueError("Source/output entry counts differ")
    for relative, expected in links.items():
        actual = destination / relative
        if os.path.isabs(os.readlink(actual)) or actual.resolve(strict=True) != destination / expected:
            raise ValueError("Invalid output link: " + str(relative))
    for record in records:
        relative = Path(record["path"])
        if sha256(source / relative) != record["source_sha256"]:
            raise ValueError("Source changed: " + str(relative))
        if sha256(destination / relative) != record["output_sha256"]:
            raise ValueError("Output changed: " + str(relative))

    report = {"status": "PASS", "completed_utc": datetime.now(timezone.utc).isoformat(),
              "source": str(source), "output": str(destination),
              "python": sys.version, "numpy": np.__version__, "protocol": 4,
              "tasks": dict(tasks), "entry_counts": dict(counts),
              "converted_episodes": len(records), "frames": sum(r["frames"] for r in records),
              "copied_files": copied, "copied_bytes": copied_bytes,
              "copied_files_manifest_sha256": copy_manifest.hexdigest(),
              "relative_links_verified": len(links), "legacy_imports_blocked": True,
              "source_low_dim_unchanged": True, "episodes": records}
    with (output_root / "validation.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print("PASS: " + str(output_root / "validation.json"), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--source-alias", action="append", default=[], type=Path,
                        help="Explicit original test root used by absolute symlinks")
    args = parser.parse_args()
    migrate(args.source, args.output_root, args.source_alias)


if __name__ == "__main__":
    main()
