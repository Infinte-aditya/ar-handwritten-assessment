"""The ScriptMark desktop app: navigation shell around the five views.

Launch with ``scriptmark app`` or ``python -m scriptmark.ui.app``. Set ``SCRIPTMARK_WEB_PORT`` to serve the same
interface in a browser instead of a desktop window.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Protocol

import flet as ft

from scriptmark.store import SessionStore
from scriptmark.ui import theme as t
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController, default_settings
from scriptmark.ui.views.assessment import AssessmentView
from scriptmark.ui.views.grade import GradeView
from scriptmark.ui.views.results import ResultsView
from scriptmark.ui.views.review import ReviewView
from scriptmark.ui.views.settings import SettingsView

log = logging.getLogger(__name__)

DESTINATIONS: list[tuple[str, str, ft.IconData, ft.IconData]] = [
    ("assessment", "Assessment", ft.Icons.ASSIGNMENT_OUTLINED, ft.Icons.ASSIGNMENT),
    ("grade", "Grade", ft.Icons.AUTO_AWESOME_OUTLINED, ft.Icons.AUTO_AWESOME),
    ("review", "Review", ft.Icons.RATE_REVIEW_OUTLINED, ft.Icons.RATE_REVIEW),
    ("results", "Results", ft.Icons.TABLE_CHART_OUTLINED, ft.Icons.TABLE_CHART),
    ("settings", "Settings", ft.Icons.SETTINGS_OUTLINED, ft.Icons.SETTINGS),
]


class View(Protocol):
    name: str
    root: ft.Container

    def build(self) -> ft.Control: ...
    def refresh(self) -> None: ...


class AppShell:
    """Owns the controller, the five views and the chrome around them."""

    def __init__(self, page: ft.Page | None, controller: AppController, initial: str | None = None) -> None:
        self.page = page
        self.controller = controller
        self.ctx = UiContext(controller, page)
        self.ctx.navigate = self.navigate
        self.ctx.state_changed = self.refresh_chrome
        self.ctx.busy_changed = self._on_busy
        self.views: dict[str, View] = {
            "assessment": AssessmentView(self.ctx),
            "grade": GradeView(self.ctx),
            "review": ReviewView(self.ctx),
            "results": ResultsView(self.ctx),
            "settings": SettingsView(self.ctx),
        }
        self.names = [d[0] for d in DESTINATIONS]
        self.current = initial if initial in self.views else ("review" if controller.scripts else "assessment")

        self.busy_bar = ft.ProgressBar(visible=False, bar_height=3)
        self.banner = ft.Container(visible=False)
        self.content = ft.Container(expand=True)
        self.rail = ft.NavigationRail(
            selected_index=self.names.index(self.current),
            label_type=ft.NavigationRailLabelType.ALL,
            min_width=88,
            group_alignment=-0.9,
            leading=ft.Container(
                ft.Column(
                    [
                        ft.Icon(ft.Icons.FACT_CHECK, color=ft.Colors.PRIMARY, size=30),
                        ft.Text("ScriptMark", size=12, weight=ft.FontWeight.W_700, color=ft.Colors.PRIMARY),
                    ],
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    spacing=2,
                ),
                padding=ft.Padding.only(top=t.SPACE_M, bottom=t.SPACE_M),
            ),
            destinations=[
                ft.NavigationRailDestination(icon=icon, selected_icon=selected, label=label)
                for _, label, icon, selected in DESTINATIONS
            ],
            on_change=self._on_nav,
        )
        self.root = ft.Column(
            [
                self.busy_bar,
                ft.Row(
                    [
                        self.rail,
                        ft.VerticalDivider(width=1),
                        ft.Column([self.banner, self.content], spacing=0, expand=True),
                    ],
                    expand=True,
                    spacing=0,
                ),
            ],
            spacing=0,
            expand=True,
        )
        self.content.content = self.views[self.current].build()
        self.refresh_chrome(update=False)

    # ------------------------------------------------------------------ chrome

    def refresh_chrome(self, update: bool = True) -> None:
        """Demo banner and the "to review" badge on the Review destination."""
        c = self.controller
        if c.demo_mode:
            self.banner.visible = True
            self.banner.content = ft.Row(
                [
                    ft.Icon(ft.Icons.SCIENCE, size=18, color=t.STATUS_COLOURS["partial"]),
                    ft.Text(
                        "Demo mode: the AI answers are recorded, so only the bundled demo scripts can be graded.",
                        size=13,
                        expand=True,
                    ),
                    ft.TextButton(content="Settings", on_click=lambda e: self.navigate("settings")),
                ],
                spacing=t.SPACE_S,
            )
            self.banner.bgcolor = t.tint(t.STATUS_COLOURS["partial"], 0.16)
            self.banner.padding = ft.Padding.symmetric(horizontal=t.SPACE_L, vertical=2)
        else:
            self.banner.visible = False
        pending = len(c.needing_review())
        review = self.rail.destinations[self.names.index("review")]
        review.badge = ft.Badge(label=str(pending)) if pending else None
        if update:
            self.ctx.update()

    def _on_busy(self, busy: bool) -> None:
        self.busy_bar.visible = busy
        self.ctx.update(self.busy_bar)

    # ------------------------------------------------------------------ navigation

    def _on_nav(self, e: Any) -> None:
        self.navigate(self.names[int(e.control.selected_index)])

    def navigate(self, name: str) -> None:
        if name not in self.views:
            return
        self.current = name
        self.rail.selected_index = self.names.index(name)
        view = self.views[name]
        view.refresh()
        self.content.content = view.root
        self.refresh_chrome(update=False)
        self.ctx.update()

    # ------------------------------------------------------------------ keyboard

    def on_keyboard(self, e: ft.KeyboardEvent) -> None:
        if e.ctrl or e.alt or e.meta or self.current != "review":
            return
        view = self.views["review"]
        if isinstance(view, ReviewView) and e.key:
            view.on_key(e.key)


def build_controller() -> AppController:
    settings = default_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    controller = AppController(SessionStore(settings.data_dir / "scriptmark.db"), settings)
    try:
        controller.open_latest()
    except Exception:
        log.warning("could not reopen the last assessment", exc_info=True)
    return controller


def main(page: ft.Page, controller: AppController | None = None, initial: str | None = None) -> AppShell:
    page.title = t.APP_TITLE
    page.theme = t.build_theme()
    page.theme_mode = ft.ThemeMode.LIGHT
    page.padding = 0
    page.window.width = 1360
    page.window.height = 860
    page.window.min_width = 1000
    page.window.min_height = 640
    shell = AppShell(page, controller or build_controller(), initial)
    page.on_keyboard_event = shell.on_keyboard
    page.add(shell.root)
    return shell


def run(view: str | None = None) -> None:
    """Start the app; ``view`` optionally names the first screen (assessment, grade, review, results, settings).

    A desktop window opens by default; with ``SCRIPTMARK_WEB_PORT`` set the same interface is served to a browser.
    """

    def start(page: ft.Page) -> None:
        main(page, initial=view)

    port = os.environ.get("SCRIPTMARK_WEB_PORT", "").strip()
    if port.isdigit():
        ft.run(start, view=ft.AppView.WEB_BROWSER, port=int(port))
    else:
        ft.run(start)


if __name__ == "__main__":
    run()
