"""Checks for uploaded files. The file is only READ as bytes; it is never run.

An upload is held in memory, analysed and discarded. Nothing is saved under the
name the user supplied, so a malicious filename cannot reach the file system.
"""
import hashlib
import struct

from werkzeug.utils import secure_filename

MAX_UPLOAD_BYTES = 20 * 1024 * 1024          # 20 MB limit (project choice)
ALLOWED_EXTENSIONS = {".exe", ".dll", ".sys"}


def clean_filename(filename):
    """Safe version of the name, for display and the database only."""
    return secure_filename(filename or "") or "unnamed_file"


def sha256_hex(data):
    return hashlib.sha256(data).hexdigest()


def looks_like_pe(data):
    """True if the bytes have the Windows PE structure (MZ header + PE signature)."""
    if len(data) < 64 or data[:2] != b"MZ":
        return False
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    return 0 < pe_offset <= len(data) - 4 and data[pe_offset:pe_offset + 4] == b"PE\x00\x00"


def validate_upload(filename, data):
    """Returns (ok, reason). Checks run cheapest-first."""
    name = clean_filename(filename)
    if not data:
        return False, "The file is empty."
    if len(data) > MAX_UPLOAD_BYTES:
        return False, f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
    if "." not in name or "." + name.rsplit(".", 1)[1].lower() not in ALLOWED_EXTENSIONS:
        return False, "Only .exe, .dll and .sys files are accepted."
    if not looks_like_pe(data):
        return False, "The file is not a valid Windows PE file."
    return True, "OK"
