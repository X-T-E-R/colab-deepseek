"""Download IQ4_NL directly into a sealed Linux memfd; release Xet before verifying it."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import sys
from pathlib import Path

REQUIRED_SEALS = fcntl.F_SEAL_SEAL | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE


class MemfdError(RuntimeError):
    """Raised when memfd allocation, sealing, or receipt verification fails."""


def _require_full_seals(mask: int) -> None:
    if mask & REQUIRED_SEALS != REQUIRED_SEALS:
        raise MemfdError(f"Incomplete memfd seals: {mask:#x}, required {REQUIRED_SEALS:#x}")


def _remove_link(link_path: Path, target: Path) -> None:
    if link_path.is_symlink() and link_path.readlink() == target:
        link_path.unlink(missing_ok=True)


def _populate(
    proc_fd: Path,
    *,
    repo_id: str,
    revision: str,
    rfilename: str,
    expected_size: int,
    expected_sha256: str,
    displayed_filename: str,
) -> None:
    from huggingface_hub.file_download import (
        get_hf_file_metadata,
        hf_hub_url,
        xet_get,
    )

    url = hf_hub_url(repo_id, filename=rfilename, revision=revision)
    meta = get_hf_file_metadata(url, token=False)
    if meta.etag != expected_sha256:
        raise MemfdError(
            f"HF metadata etag mismatch for {rfilename}: {meta.etag} != {expected_sha256}"
        )
    if meta.size != expected_size:
        raise MemfdError(
            f"HF metadata size mismatch for {rfilename}: {meta.size} != {expected_size}"
        )
    if not getattr(meta, "xet_file_data", None):
        raise MemfdError(f"HF metadata missing xet_file_data for {rfilename}")
    xet_get(
        incomplete_path=proc_fd,
        xet_file_data=meta.xet_file_data,
        headers={},
        expected_size=expected_size,
        displayed_filename=displayed_filename,
    )


def hold(table: dict, link: Path, receipt: Path, sealed_fd: int | None) -> None:
    os.umask(0o077)
    if sealed_fd is None:
        fd = os.memfd_create("ds1214-engram-iq4nl", os.MFD_ALLOW_SEALING)
        _populate(
            Path(f"/proc/{os.getpid()}/fd/{fd}"),
            repo_id=table["repo_id"], revision=table["revision"], rfilename=table["rfilename"],
            expected_size=table["size"], expected_sha256=table["sha256"], displayed_filename=link.name,
        )
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, REQUIRED_SEALS)
        # Drop Xet's worker threads and allocator arenas without copying the sealed bytes.
        os.set_inheritable(fd, True)
        os.execv(sys.executable, [sys.executable, "-I", "-S", "-Bu", __file__, *sys.argv[1:], "--sealed-fd", str(fd)])

    fd = sealed_fd
    os.set_inheritable(fd, False)
    proc_fd = Path(f"/proc/{os.getpid()}/fd/{fd}")
    if os.fstat(fd).st_size != table["size"]:
        raise MemfdError("Engram size mismatch")
    _require_full_seals(fcntl.fcntl(fd, fcntl.F_GET_SEALS))
    with proc_fd.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != table["sha256"]:
            raise MemfdError("sealed Engram SHA-256 mismatch")
    signals = {signal.SIGINT, signal.SIGTERM}
    signal.pthread_sigmask(signal.SIG_BLOCK, signals)
    if link.is_symlink() and not link.exists():
        link.unlink()
    link.symlink_to(proc_fd)
    try:
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(pid=os.getpid(), fd=fd, sha256=table["sha256"])))
        tmp.replace(receipt)
        signal.sigwait(signals)
    finally:
        receipt.unlink(missing_ok=True)
        _remove_link(link, proc_fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("link", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--sealed-fd", type=int)
    args = parser.parse_args()
    pins = json.loads(Path(__file__).with_name("pins.json").read_text())
    hold(dict(pins["table"], repo_id=pins["repo_id"], revision=pins["sha"]), args.link, args.receipt, args.sealed_fd)
