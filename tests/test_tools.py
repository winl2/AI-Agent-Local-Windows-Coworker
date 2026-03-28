"""
tests/test_tools.py — Unit tests for file_tool and system_tool.

All tests are self-contained:
  - file_tool tests create a temporary directory and clean it up after each test.
  - system_tool tests mock subprocess/psutil so no real apps are launched or killed.
"""

import sys
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent))

import unittest
from tools.file_tool import (
    scan_directory, find_large_files, find_temp_files, delete_files,
    FileEntry, ScanResult, BLOCKED_PATHS,
)
from tools.system_tool import (
    open_app, list_running_apps, kill_app,
    _resolve_app_name, _is_blocked_process, APP_MAP, BLOCKED_PROCESSES,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tmp() -> Path:
    """Create a fresh temporary directory for one test."""
    return Path(tempfile.mkdtemp(prefix="agent_test_"))


def _write(p: Path, content: bytes = b"x") -> Path:
    """Write a file with given content and return its path."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return p


# ---------------------------------------------------------------------------
# FileEntry tests
# ---------------------------------------------------------------------------

class TestFileEntry(unittest.TestCase):

    def test_size_human_bytes(self):
        e = FileEntry(Path("f.txt"), 512)
        self.assertIn("B", e.size_human)

    def test_size_human_kb(self):
        e = FileEntry(Path("f.txt"), 2048)
        self.assertIn("KB", e.size_human)

    def test_size_human_mb(self):
        e = FileEntry(Path("f.txt"), 2 * 1024 * 1024)
        self.assertIn("MB", e.size_human)

    def test_size_mb_calculation(self):
        e = FileEntry(Path("f.txt"), 1024 * 1024)
        self.assertAlmostEqual(e.size_mb, 1.0)


# ---------------------------------------------------------------------------
# scan_directory tests
# ---------------------------------------------------------------------------

class TestScanDirectory(unittest.TestCase):

    def setUp(self):
        self.tmp = _make_tmp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_basic_scan_counts_files(self):
        _write(self.tmp / "a.txt", b"hello")
        _write(self.tmp / "b.txt", b"world")
        result = scan_directory(self.tmp)
        self.assertTrue(result.ok)
        self.assertEqual(result.file_count, 2)

    def test_scan_counts_directories(self):
        (self.tmp / "subdir").mkdir()
        _write(self.tmp / "subdir" / "x.txt", b"data")
        result = scan_directory(self.tmp)
        self.assertTrue(result.ok)
        self.assertGreaterEqual(result.dir_count, 1)

    def test_scan_calculates_total_size(self):
        _write(self.tmp / "a.txt", b"A" * 1000)
        _write(self.tmp / "b.txt", b"B" * 2000)
        result = scan_directory(self.tmp)
        self.assertTrue(result.ok)
        self.assertEqual(result.total_bytes, 3000)

    def test_scan_empty_directory(self):
        result = scan_directory(self.tmp)
        self.assertTrue(result.ok)
        self.assertEqual(result.file_count, 0)
        self.assertEqual(result.total_bytes, 0)

    def test_scan_nonexistent_path(self):
        result = scan_directory(self.tmp / "does_not_exist")
        self.assertFalse(result.ok)
        self.assertIn("exist", result.error.lower())

    def test_scan_file_instead_of_dir(self):
        f = _write(self.tmp / "file.txt")
        result = scan_directory(f)
        self.assertFalse(result.ok)
        self.assertIn("directory", result.error.lower())

    def test_scan_top_files_sorted_by_size(self):
        _write(self.tmp / "small.txt", b"x" * 100)
        _write(self.tmp / "large.txt", b"x" * 5000)
        _write(self.tmp / "medium.txt", b"x" * 1000)
        result = scan_directory(self.tmp)
        self.assertTrue(result.ok)
        self.assertGreaterEqual(len(result.top_files), 3)
        # Largest should be first
        self.assertEqual(result.top_files[0].size_bytes, 5000)

    def test_scan_blocked_path(self):
        result = scan_directory(r"C:\Windows")
        self.assertFalse(result.ok)
        self.assertIn("Blocked", result.error)


# ---------------------------------------------------------------------------
# find_large_files tests
# ---------------------------------------------------------------------------

class TestFindLargeFiles(unittest.TestCase):

    def setUp(self):
        self.tmp = _make_tmp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_finds_files_above_threshold(self):
        _write(self.tmp / "big.txt",   b"x" * (60 * 1024 * 1024))   # 60 MB
        _write(self.tmp / "small.txt", b"x" * 1024)                   # 1 KB
        result = find_large_files(self.tmp, threshold_mb=50)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)
        self.assertIn("big.txt", str(result[0].path))

    def test_returns_empty_when_nothing_large(self):
        _write(self.tmp / "small.txt", b"x" * 100)
        result = find_large_files(self.tmp, threshold_mb=50)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_sorted_largest_first(self):
        _write(self.tmp / "a.txt", b"x" * (80 * 1024 * 1024))
        _write(self.tmp / "b.txt", b"x" * (60 * 1024 * 1024))
        result = find_large_files(self.tmp, threshold_mb=50)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 2)
        self.assertGreater(result[0].size_bytes, result[1].size_bytes)

    def test_nonexistent_path_returns_error_string(self):
        result = find_large_files(self.tmp / "ghost")
        self.assertIsInstance(result, str)

    def test_blocked_path_returns_error_string(self):
        result = find_large_files(r"C:\Windows")
        self.assertIsInstance(result, str)
        self.assertIn("Blocked", result)


# ---------------------------------------------------------------------------
# find_temp_files tests
# ---------------------------------------------------------------------------

class TestFindTempFiles(unittest.TestCase):

    def setUp(self):
        self.tmp = _make_tmp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_finds_tmp_extension(self):
        _write(self.tmp / "cache.tmp")
        result = find_temp_files(self.tmp)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 1)

    def test_finds_pyc_files(self):
        _write(self.tmp / "module.pyc")
        result = find_temp_files(self.tmp)
        self.assertIsInstance(result, list)
        self.assertTrue(any("module.pyc" in str(p) for p in result))

    def test_finds_bak_files(self):
        _write(self.tmp / "data.bak")
        result = find_temp_files(self.tmp)
        self.assertIsInstance(result, list)
        self.assertTrue(any(".bak" in str(p) for p in result))

    def test_finds_thumbs_db(self):
        _write(self.tmp / "Thumbs.db")
        result = find_temp_files(self.tmp)
        self.assertIsInstance(result, list)
        self.assertTrue(any("Thumbs.db" in str(p) for p in result))

    def test_does_not_flag_normal_files(self):
        _write(self.tmp / "main.py")
        _write(self.tmp / "notes.txt")
        result = find_temp_files(self.tmp)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_empty_directory_returns_empty_list(self):
        result = find_temp_files(self.tmp)
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_blocked_path_returns_error_string(self):
        result = find_temp_files(r"C:\Windows")
        self.assertIsInstance(result, str)
        self.assertIn("Blocked", result)


# ---------------------------------------------------------------------------
# delete_files tests (confirm=False to avoid interactive prompts in tests)
# ---------------------------------------------------------------------------

class TestDeleteFiles(unittest.TestCase):

    def setUp(self):
        self.tmp = _make_tmp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_deletes_existing_file(self):
        f = _write(self.tmp / "bye.txt")
        self.assertTrue(f.exists())
        deleted, errors = delete_files([f], confirm=False)
        self.assertEqual(deleted, 1)
        self.assertEqual(errors, [])
        self.assertFalse(f.exists())

    def test_returns_error_for_nonexistent_file(self):
        deleted, errors = delete_files([self.tmp / "ghost.txt"], confirm=False)
        self.assertEqual(deleted, 0)
        self.assertTrue(len(errors) > 0)

    def test_blocked_path_not_deleted(self):
        deleted, errors = delete_files([Path(r"C:\Windows\system32")], confirm=False)
        self.assertEqual(deleted, 0)
        self.assertTrue(len(errors) > 0)
        self.assertTrue(any("Blocked" in e for e in errors))

    def test_empty_list_returns_zero(self):
        deleted, errors = delete_files([], confirm=False)
        self.assertEqual(deleted, 0)

    def test_deletes_multiple_files(self):
        files = [_write(self.tmp / f"f{i}.txt") for i in range(3)]
        deleted, errors = delete_files(files, confirm=False)
        self.assertEqual(deleted, 3)
        self.assertEqual(errors, [])
        for f in files:
            self.assertFalse(f.exists())


# ---------------------------------------------------------------------------
# system_tool helper tests (no psutil / subprocess calls)
# ---------------------------------------------------------------------------

class TestAppNameResolution(unittest.TestCase):

    def test_chrome_resolves_to_exe(self):
        self.assertEqual(_resolve_app_name("chrome"), "chrome.exe")

    def test_notepad_resolves(self):
        self.assertEqual(_resolve_app_name("notepad"), "notepad.exe")

    def test_unknown_name_gets_exe_suffix(self):
        result = _resolve_app_name("mygame")
        self.assertEqual(result, "mygame.exe")

    def test_already_has_exe_suffix(self):
        result = _resolve_app_name("custom.exe")
        self.assertEqual(result, "custom.exe")

    def test_case_insensitive(self):
        self.assertEqual(_resolve_app_name("Chrome"), "chrome.exe")
        self.assertEqual(_resolve_app_name("NOTEPAD"), "notepad.exe")


class TestBlockedProcessCheck(unittest.TestCase):

    def test_svchost_is_blocked(self):
        self.assertTrue(_is_blocked_process("svchost.exe"))

    def test_lsass_is_blocked(self):
        self.assertTrue(_is_blocked_process("lsass.exe"))

    def test_explorer_is_blocked(self):
        self.assertTrue(_is_blocked_process("explorer.exe"))

    def test_python_is_blocked(self):
        self.assertTrue(_is_blocked_process("python.exe"))

    def test_chrome_is_not_blocked(self):
        self.assertFalse(_is_blocked_process("chrome.exe"))

    def test_notepad_is_not_blocked(self):
        self.assertFalse(_is_blocked_process("notepad.exe"))

    def test_case_insensitive(self):
        self.assertTrue(_is_blocked_process("LSASS.EXE"))


# ---------------------------------------------------------------------------
# open_app tests (subprocess mocked)
# ---------------------------------------------------------------------------

class TestOpenApp(unittest.TestCase):

    @patch("tools.system_tool.os.startfile")
    def test_open_known_app_success(self, mock_start):
        mock_start.return_value = None
        success, msg = open_app("notepad")
        self.assertTrue(success)
        self.assertIn("notepad.exe", msg)

    @patch("tools.system_tool.os.startfile", side_effect=FileNotFoundError)
    @patch("tools.system_tool.subprocess.Popen")
    def test_fallback_to_subprocess(self, mock_popen, mock_start):
        mock_popen.return_value = MagicMock()
        success, msg = open_app("notepad")
        self.assertTrue(success)

    @patch("tools.system_tool.os.startfile", side_effect=FileNotFoundError)
    @patch("tools.system_tool.subprocess.Popen", side_effect=Exception("not found"))
    def test_open_nonexistent_app_fails(self, mock_popen, mock_start):
        success, msg = open_app("definitelynotanapp123")
        self.assertFalse(success)
        self.assertIn("not found", msg.lower())

    def test_empty_name_fails(self):
        success, msg = open_app("")
        self.assertFalse(success)


# ---------------------------------------------------------------------------
# kill_app safety tests (psutil mocked)
# ---------------------------------------------------------------------------

class TestKillAppSafety(unittest.TestCase):

    @patch("tools.system_tool._PSUTIL", True)
    @patch("tools.system_tool.psutil", create=True)
    def test_blocks_system_process(self, mock_psutil):
        # Even with psutil available, svchost must be blocked before any process lookup
        mock_psutil.process_iter.return_value = []
        killed, errors = kill_app("svchost.exe", confirm=False)
        self.assertEqual(killed, 0)
        self.assertTrue(len(errors) > 0)
        self.assertTrue(any("Blocked" in e or "protected" in e for e in errors))

    def test_blocks_lsass(self):
        killed, errors = kill_app("lsass.exe", confirm=False)
        self.assertEqual(killed, 0)
        self.assertGreater(len(errors), 0)

    def test_blocks_explorer(self):
        killed, errors = kill_app("explorer", confirm=False)
        self.assertEqual(killed, 0)

    def test_empty_name_returns_error(self):
        killed, errors = kill_app("", confirm=False)
        self.assertEqual(killed, 0)
        self.assertGreater(len(errors), 0)

    @patch("tools.system_tool._PSUTIL", False)
    def test_no_psutil_returns_error(self):
        killed, errors = kill_app("chrome", confirm=False)
        self.assertEqual(killed, 0)
        self.assertTrue(any("psutil" in e for e in errors))


# ---------------------------------------------------------------------------
# Controller NL routing tests
# ---------------------------------------------------------------------------

class TestControllerNLRouting(unittest.TestCase):
    """Verify that natural-language phrasings route to the right command."""

    def setUp(self):
        from agent.controller import AgentController
        from unittest.mock import MagicMock
        self.ctrl = AgentController.__new__(AgentController)
        self.ctrl.settings = {
            "active_model": None, "ollama_host": "http://localhost:11434",
            "ollama_timeout": 5, "agent_mode": "auto", "log_level": "WARNING",
            "system_prompt": "",
        }
        import logging
        self.ctrl.brain         = MagicMock()
        self.ctrl.history       = MagicMock()
        self.ctrl.policy        = MagicMock()
        self.ctrl._active_model = "llama3.2:latest"
        self.ctrl._log          = logging.getLogger("test")

    @patch("tools.system_tool.os.startfile")
    def test_nl_open_chrome(self, mock_start):
        mock_start.return_value = None
        _, output = self.ctrl.handle("open chrome")
        self.assertIn("chrome", output.lower())

    @patch("agent.controller.scan_directory")   # patch where it is *used*, not where defined
    def test_nl_scan_with_shortcut(self, mock_scan):
        from tools.file_tool import ScanResult
        from pathlib import Path
        mock_scan.return_value = ScanResult(root=Path("."), file_count=5,
                                             dir_count=2, total_bytes=1024)
        _, output = self.ctrl.handle("scan downloads")
        mock_scan.assert_called_once()

    def test_nl_apps_variants(self):
        with patch("agent.controller.list_running_apps", return_value=[]):
            for phrase in ("apps", "list apps", "show running apps"):
                _, output = self.ctrl.handle(phrase)
                # Either "process(es) shown" or psutil-not-installed message
                self.assertTrue(
                    "process" in output.lower() or "psutil" in output.lower(),
                    f"Unexpected output: {output}"
                )

    def test_kill_blocked_process_via_nl(self):
        _, output = self.ctrl.handle("kill explorer")
        self.assertTrue(
            "Blocked" in output or "protected" in output or "error" in output.lower(),
            f"Expected block message, got: {output}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
