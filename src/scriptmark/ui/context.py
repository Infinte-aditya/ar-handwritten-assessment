"""Services every view needs: the controller, notifications, background work and navigation.

Views receive a ``UiContext`` instead of the Flet page so they can be built (and tested) without a running app:
with ``page=None`` notifications are collected in ``messages`` and updates are no-ops.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ParamSpec, Protocol, TypeVar

import flet as ft

from scriptmark.ui.controller import AppController, friendly_error

log = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")


class Refreshable(Protocol):
    def refresh(self) -> None: ...


class UiContext:
    def __init__(self, controller: AppController, page: ft.Page | None = None) -> None:
        self.controller = controller
        self.page = page
        self.messages: list[tuple[str, bool]] = []
        self.navigate: Callable[[str], Any] = lambda name: None
        self.state_changed: Callable[[], Any] = lambda: None  # refresh shell chrome (banner, badges)
        self.busy_changed: Callable[[bool], Any] = lambda busy: None
        self.text_editing = False  # a text field has focus: single-key shortcuts are off
        self._busy = 0
        self._file_picker: ft.FilePicker | None = None
        self._upload_dirs: list[Path] = []
        atexit.register(self.cleanup_uploads)

    # ------------------------------------------------------------------ page helpers

    @property
    def is_web(self) -> bool:
        return bool(self.page is not None and self.page.web)

    def update(self, *controls: ft.Control) -> None:
        if self.page is None:
            return
        try:
            self.page.update(*controls)
        except Exception:  # a control removed mid-update must never crash a handler
            log.debug("page update failed", exc_info=True)

    def notify(self, message: str, *, error: bool = False) -> None:
        """Friendly SnackBar (or a stored message when there is no page)."""
        self.messages.append((message, error))
        if self.page is None:
            return
        colour = ft.Colors.ERROR if error else None
        bar = ft.SnackBar(
            content=ft.Row(
                [
                    ft.Icon(
                        ft.Icons.ERROR_OUTLINE if error else ft.Icons.CHECK_CIRCLE_OUTLINE,
                        color=ft.Colors.ON_ERROR if error else ft.Colors.ON_INVERSE_SURFACE,
                    ),
                    ft.Text(message, color=ft.Colors.ON_ERROR if error else None, expand=True),
                ],
                spacing=12,
            ),
            bgcolor=colour,
            behavior=ft.SnackBarBehavior.FLOATING,
            show_close_icon=error,
            duration=ft.Duration(seconds=8 if error else 4),
            width=560,
        )
        try:
            self.page.show_dialog(bar)
        except Exception:
            log.debug("could not show snackbar", exc_info=True)

    def fail(self, exc: BaseException) -> None:
        log.error("action failed", exc_info=exc)
        self.notify(friendly_error(exc), error=True)

    # ------------------------------------------------------------------ background work

    @property
    def busy(self) -> bool:
        return self._busy > 0

    async def run_blocking(self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Run blocking work in a worker thread; the UI stays responsive meanwhile."""
        self._busy += 1
        if self._busy == 1:
            self.busy_changed(True)
        try:
            return await asyncio.to_thread(fn, *args, **kwargs)
        finally:
            self._busy -= 1
            if self._busy == 0:
                self.busy_changed(False)

    def spawn(self, fn: Callable[[], Any]) -> None:
        """Start an async handler on the page's event loop (a no-op when there is no running page)."""
        if self.page is None:
            return
        try:
            self.page.run_task(fn)
        except Exception:
            log.debug("could not start background task", exc_info=True)

    def thread_safe(self, fn: Callable[..., Any]) -> Callable[..., None]:
        """Wrap a UI callback so it can be called from a worker thread (runs on the UI event loop)."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def call(*args: Any) -> None:
            if loop is None or loop.is_closed():
                fn(*args)
            else:
                loop.call_soon_threadsafe(lambda: fn(*args))

        return call

    # ------------------------------------------------------------------ files

    def _picker(self) -> ft.FilePicker:
        if self._file_picker is None:
            self._file_picker = ft.FilePicker()
        return self._file_picker

    def cleanup_uploads(self) -> None:
        """Delete temporary upload folders created in browser mode once files have been copied."""
        while self._upload_dirs:
            d = self._upload_dirs.pop()
            shutil.rmtree(d, ignore_errors=True)

    async def pick_files(
        self, *, title: str, extensions: list[str], multiple: bool, initial_directory: str | None = None
    ) -> list[Path]:
        """Native file dialog → local paths (in a browser the bytes are copied to a temp folder)."""
        files = await self._picker().pick_files(
            dialog_title=title,
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=extensions,
            allow_multiple=multiple,
            with_data=self.is_web,
            initial_directory=initial_directory,
        )
        out: list[Path] = []
        tmp: Path | None = None
        for f in files or []:
            if f.path:
                out.append(Path(f.path))
            elif f.bytes:
                if tmp is None:
                    tmp = Path(tempfile.mkdtemp(prefix="scriptmark-upload-"))
                    self._upload_dirs.append(tmp)
                target = tmp / Path(f.name).name
                target.write_bytes(f.bytes)
                out.append(target)
        return out

    async def save_file(
        self, *, title: str, file_name: str, extensions: list[str], data: bytes | None = None
    ) -> Path | None:
        path = await self._picker().save_file(
            dialog_title=title,
            file_name=file_name,
            file_type=ft.FilePickerFileType.CUSTOM,
            allowed_extensions=extensions,
            src_bytes=data if self.is_web else None,
        )
        return Path(path) if path else None

    async def pick_directory(self, title: str) -> Path | None:
        if self.is_web:
            return None
        path = await self._picker().get_directory_path(dialog_title=title)
        return Path(path) if path else None
