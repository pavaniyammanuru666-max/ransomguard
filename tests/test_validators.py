import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.security import validators as v


def fake_pe(size=200):
    """Smallest harmless byte string that has the PE structure (not a program)."""
    data = bytearray(size)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, 0x80)
    data[0x80:0x84] = b"PE\x00\x00"
    return bytes(data)


class ValidatorTests(unittest.TestCase):
    def test_valid_pe_accepted(self):
        self.assertEqual(v.validate_upload("tool.exe", fake_pe()), (True, "OK"))

    def test_empty_file_rejected(self):
        self.assertFalse(v.validate_upload("tool.exe", b"")[0])

    def test_wrong_extension_rejected(self):
        self.assertFalse(v.validate_upload("notes.txt", fake_pe())[0])

    def test_text_renamed_to_exe_rejected(self):
        self.assertFalse(v.validate_upload("fake.exe", b"hello world" * 20)[0])

    def test_oversized_file_rejected(self):
        big = fake_pe() + b"\x00" * v.MAX_UPLOAD_BYTES
        self.assertFalse(v.validate_upload("big.exe", big)[0])

    def test_dangerous_filename_cleaned(self):
        cleaned = v.clean_filename("../../etc/passwd\x00.exe")
        self.assertNotIn("/", cleaned)
        self.assertNotIn("..", cleaned)

    def test_hash_is_sha256(self):
        self.assertEqual(v.sha256_hex(b"abc"),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


if __name__ == "__main__":
    unittest.main()
