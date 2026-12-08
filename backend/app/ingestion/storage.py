"""Saving uploaded PDFs to disk, content-addressed by SHA-256."""
import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

PDF_MAGIC = b"%PDF-"
CHUNK_SIZE = 1024 * 1024


class UploadRejected(ValueError):
    """The upload is not acceptable (wrong type, too large, empty)."""


@dataclass(frozen=True)
class StoredFile:
    path: Path
    sha256: str
    size_bytes: int


def save_pdf_stream(stream: BinaryIO, dest_dir: Path, max_bytes: int) -> StoredFile:
    """Stream an upload to `dest_dir/<sha256>.pdf`, hashing as it goes.

    Streaming (rather than reading the whole file into memory) keeps memory flat for 80 MB RHPs.
    The file is written to a temp name first and only renamed once it is fully validated,
    so a failed upload never leaves a half-written file under a real checksum name.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    size = 0
    fd, tmp_name = tempfile.mkstemp(dir=dest_dir, suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out:
            first = True
            while chunk := stream.read(CHUNK_SIZE):
                if first:
                    if not chunk.lstrip()[:5].startswith(PDF_MAGIC):
                        raise UploadRejected("File is not a PDF (missing %PDF- header).")
                    first = False
                size += len(chunk)
                if size > max_bytes:
                    raise UploadRejected(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
                hasher.update(chunk)
                out.write(chunk)
        if size == 0:
            raise UploadRejected("File is empty.")

        sha = hasher.hexdigest()
        final_path = dest_dir / f"{sha}.pdf"
        if final_path.exists():
            tmp_path.unlink()  # identical bytes already stored
        else:
            tmp_path.replace(final_path)
        return StoredFile(path=final_path, sha256=sha, size_bytes=size)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
