"""
browser_tools.py — Browser automation using Playwright (synchronous API).

Install dependencies (one-time):
    pip install playwright
    playwright install chromium

Supported action_types:
    open       — Navigate to a URL, return page title
    screenshot — Capture a full-page screenshot (saved to logs/screenshots/)
    click      — Click an element by CSS selector
    fill_form  — Fill an input field by selector + value
    submit     — Click a submit element and wait for navigation
    get_text   — Extract visible text from page body (or a given selector)
    wait       — Wait for an element to appear
    close      — Close the browser and release resources

Safety notes:
    - The browser runs in non-headless (visible) mode by default so the user
      can see exactly what the agent is doing at all times.
    - fill_form / submit / click are CONFIRM-risk — the controller and
      executor both ask before running them.
    - Screenshots are saved under D:\\AI-Agent\\logs\\screenshots\\.
"""

from __future__ import annotations

import datetime
from pathlib import Path

SCREENSHOT_DIR = Path(r"D:\AI-Agent\logs\screenshots")


class BrowserTools:
    """
    Browser automation via Playwright (synchronous API).

    Lazy-initialized — the browser only starts when the first action runs.
    Call close() or use the 'close' action to release resources.
    """

    def __init__(self, headless: bool = False):
        self.headless = headless
        self._playwright = None
        self._browser = None
        self._page = None
        self._available = self._check_deps()

    # ------------------------------------------------------------------
    # Dependency check
    # ------------------------------------------------------------------

    def _check_deps(self) -> bool:
        try:
            import playwright  # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------------------------------------------
    # Browser lifecycle
    # ------------------------------------------------------------------

    def _ensure_browser(self) -> bool:
        """Start browser if not already running. Returns True on success."""
        if not self._available:
            print("[BrowserTools] Playwright is not installed.")
            print("  Fix: pip install playwright && playwright install chromium")
            return False
        if self._browser is not None:
            return True
        try:
            from playwright.sync_api import sync_playwright
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            context = self._browser.new_context()
            self._page = context.new_page()
            return True
        except Exception as exc:
            print(f"[BrowserTools] Failed to start browser: {exc}")
            return False

    def close(self) -> None:
        """Close the browser and release Playwright resources."""
        self._close("", _internal=True)

    # ------------------------------------------------------------------
    # Public dispatch
    # ------------------------------------------------------------------

    def execute(self, action_type: str, target: str, **kwargs) -> dict:
        """
        Dispatch a browser action.

        Parameters
        ----------
        action_type : str
            One of: open, screenshot, click, fill_form, submit,
                    get_text, wait, close
        target : str
            URL (for open / screenshot / get_text) or CSS selector
            (for click / fill_form / submit / wait)
        **kwargs
            Action-specific arguments, e.g. value= for fill_form,
            timeout= for wait, save_path= for screenshot.

        Returns
        -------
        dict with keys: success, action_type, target, result (or reason)
        """
        handlers = {
            "open":       self._open,
            "screenshot": self._screenshot,
            "click":      self._click,
            "fill_form":  self._fill_form,
            "submit":     self._submit,
            "get_text":   self._get_text,
            "wait":       self._wait,
            "close":      self._close,
        }
        handler = handlers.get(action_type)
        if handler is None:
            print(f"[BrowserTools] Unknown action_type: {action_type!r}")
            return {"success": False, "reason": f"unknown_action: {action_type}"}
        return handler(target, **kwargs)

    # ------------------------------------------------------------------
    # Action implementations
    # ------------------------------------------------------------------

    def _open(self, url: str, **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=15000)
            title = self._page.title()
            print(f"[Browser] Opened : {self._page.url}")
            print(f"[Browser] Title  : {title}")
            return {
                "success": True, "action_type": "open",
                "target": url, "result": title, "url": self._page.url,
            }
        except Exception as exc:
            return {"success": False, "action_type": "open",
                    "target": url, "reason": str(exc)}

    def _screenshot(self, url: str, save_path: str = "", **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            # Navigate first if a URL is given
            if url and url.startswith("http"):
                self._page.goto(url, wait_until="domcontentloaded", timeout=15000)

            SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
            if not save_path:
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = str(SCREENSHOT_DIR / f"screenshot_{ts}.png")

            self._page.screenshot(path=save_path, full_page=True)
            print(f"[Browser] Screenshot saved: {save_path}")
            return {
                "success": True, "action_type": "screenshot",
                "target": url, "result": save_path,
            }
        except Exception as exc:
            return {"success": False, "action_type": "screenshot",
                    "target": url, "reason": str(exc)}

    def _click(self, selector: str, **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            self._page.click(selector, timeout=5000)
            print(f"[Browser] Clicked: {selector}")
            return {"success": True, "action_type": "click",
                    "target": selector, "result": "clicked"}
        except Exception as exc:
            return {"success": False, "action_type": "click",
                    "target": selector, "reason": str(exc)}

    def _fill_form(self, selector: str, value: str = "", **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            self._page.fill(selector, value)
            print(f"[Browser] Filled {selector!r} with {value!r}")
            return {"success": True, "action_type": "fill_form",
                    "target": selector, "result": "filled"}
        except Exception as exc:
            return {"success": False, "action_type": "fill_form",
                    "target": selector, "reason": str(exc)}

    def _submit(self, selector: str, **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            self._page.click(selector)
            self._page.wait_for_load_state("domcontentloaded", timeout=10000)
            print(f"[Browser] Submitted via: {selector}")
            return {"success": True, "action_type": "submit",
                    "target": selector, "result": "submitted"}
        except Exception as exc:
            return {"success": False, "action_type": "submit",
                    "target": selector, "reason": str(exc)}

    def _get_text(self, selector: str = "body", **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            css = selector
            # If target looks like a URL, navigate first then read body
            if selector.startswith("http"):
                self._page.goto(selector, wait_until="domcontentloaded", timeout=15000)
                css = "body"
            text = self._page.inner_text(css)
            # Collapse blank lines
            text = "\n".join(line for line in text.splitlines() if line.strip())
            print(f"[Browser] Extracted {len(text)} chars from {css!r}")
            return {"success": True, "action_type": "get_text",
                    "target": selector, "result": text}
        except Exception as exc:
            return {"success": False, "action_type": "get_text",
                    "target": selector, "reason": str(exc)}

    def _wait(self, selector: str, timeout: int = 5000, **kwargs) -> dict:
        if not self._ensure_browser():
            return {"success": False, "reason": "browser_unavailable"}
        try:
            self._page.wait_for_selector(selector, timeout=timeout)
            print(f"[Browser] Element visible: {selector}")
            return {"success": True, "action_type": "wait",
                    "target": selector, "result": "found"}
        except Exception as exc:
            return {"success": False, "action_type": "wait",
                    "target": selector, "reason": str(exc)}

    def _close(self, *args, _internal: bool = False, **kwargs) -> dict:
        """Close the browser and release all Playwright resources."""
        try:
            if self._browser:
                self._browser.close()
                self._browser = None
                self._page = None
            if self._playwright:
                self._playwright.stop()
                self._playwright = None
            if not _internal:
                print("[Browser] Closed.")
            return {"success": True, "action_type": "close",
                    "target": "", "result": "closed"}
        except Exception as exc:
            return {"success": False, "action_type": "close", "reason": str(exc)}
