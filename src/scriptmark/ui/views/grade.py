"""Grade view: choose a student's page photos, grade them in the background, see the summary."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any, cast

import flet as ft

from scriptmark.export import display_name
from scriptmark.models import ScriptResult
from scriptmark.pipeline.engine import Mode
from scriptmark.ui import theme as t
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController, fmt_mark

IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"]
MODES: list[tuple[str, str]] = [
    ("auto", "Detect automatically"),
    ("template", "ScriptMark answer sheets"),
    ("whole_page", "Ordinary pages"),
]


class GradeView:
    name = "grade"

    def __init__(self, ctx: UiContext) -> None:
        self.ctx = ctx
        self.pages: list[Path] = []
        self.last_result: ScriptResult | None = None
        self.grading = False
        self._assessment_id: str | None = None
        self.root = ft.Container(expand=True, padding=t.SPACE_XL)
        self.student = ft.TextField(
            label="Student name or ID (optional)",
            hint_text="e.g. Asha K. or 8B-14",
            helper="Shown in your results only. It is not sent to the AI.",
            prefix_icon=ft.Icons.PERSON_OUTLINE,
            on_focus=self._on_focus,
            on_blur=self._on_blur,
        )
        self.mode = ft.Dropdown(
            label="Page type",
            value="auto",
            options=[ft.DropdownOption(key=k, text=v) for k, v in MODES],
            width=320,
        )
        self.progress = ft.ProgressBar(value=0, bar_height=8, border_radius=4)
        self.stage = ft.Text("", size=13, color=ft.Colors.ON_SURFACE_VARIANT)
        self.progress_box = ft.Column([self.stage, self.progress], spacing=t.SPACE_S, visible=False)
        self.grade_button = t.primary_button("Grade script", ft.Icons.AUTO_AWESOME, self._on_grade)
        self.pages_column = ft.Column(spacing=t.SPACE_XS)
        self.summary = ft.Container(expand=True)

    @property
    def controller(self) -> AppController:
        return self.ctx.controller

    def build(self) -> ft.Control:
        self.refresh()
        return self.root

    def _on_focus(self, e: Any = None) -> None:
        self.ctx.text_editing = True

    def _on_blur(self, e: Any = None) -> None:
        self.ctx.text_editing = False

    # ------------------------------------------------------------------ rendering

    def refresh(self) -> None:
        current_id = self.controller.assessment.assessment_id if self.controller.assessment else None
        if current_id != self._assessment_id:
            self._assessment_id = current_id
            self.pages = []
            self.last_result = None
            self.student.value = ""
        if self.controller.key is None:
            self.root.content = t.empty_state(
                ft.Icons.ASSIGNMENT,
                "Load an answer key to start",
                "Grading needs to know the questions and marks first.",
                t.primary_button("Go to Assessment", ft.Icons.ARROW_FORWARD, lambda e: self.ctx.navigate("assessment")),
            )
            return
        self._render_pages()
        self._render_summary()
        self.grade_button.disabled = self.grading or not self.pages
        key = self.controller.key
        form = t.card(
            ft.Column(
                [
                    ft.Text("Student script", theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_600),
                    t.muted(f"For “{key.title}”. Add every page of one student's script, in order."),
                    ft.Row(
                        [
                            t.secondary_button("Choose page photos…", ft.Icons.ADD_PHOTO_ALTERNATE, self._on_pick),
                            ft.TextButton(
                                content="Clear",
                                icon=ft.Icons.CLEAR_ALL,
                                on_click=self._on_clear,
                                disabled=not self.pages,
                            ),
                        ],
                        spacing=t.SPACE_S,
                    ),
                    self.pages_column,
                    ft.Divider(height=t.SPACE_M, color=ft.Colors.TRANSPARENT),
                    self.student,
                    self.mode,
                    ft.Divider(height=t.SPACE_S, color=ft.Colors.TRANSPARENT),
                    ft.Row([self.grade_button]),
                    self.progress_box,
                ],
                spacing=t.SPACE_M,
            ),
            padding=t.SPACE_L,
        )
        self.root.content = ft.Column(
            [
                t.heading(
                    "Grade a script",
                    "The AI reads the handwriting and suggests marks. You make the final decision in Review.",
                ),
                ft.Row(
                    [ft.Container(form, width=520), self.summary],
                    spacing=t.SPACE_L,
                    vertical_alignment=ft.CrossAxisAlignment.START,
                    expand=True,
                ),
            ],
            spacing=t.SPACE_L,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

    def _render_pages(self) -> None:
        if not self.pages:
            self.pages_column.controls = [t.muted("No photos chosen yet.")]
            return
        self.pages_column.controls = [
            ft.Container(
                content=ft.Row(
                    [
                        ft.Icon(ft.Icons.IMAGE_OUTLINED, size=18, color=ft.Colors.PRIMARY),
                        ft.Text(f"Page {n}", weight=ft.FontWeight.W_600, size=13),
                        ft.Text(p.name, size=13, expand=True, overflow=ft.TextOverflow.ELLIPSIS, max_lines=1),
                        ft.IconButton(
                            ft.Icons.CLOSE,
                            icon_size=16,
                            tooltip="Remove this page",
                            on_click=self._remove_handler(n - 1),
                            disabled=self.grading,
                        ),
                    ],
                    spacing=t.SPACE_S,
                ),
                padding=ft.Padding.only(left=12, right=4),
                border_radius=8,
                bgcolor=ft.Colors.SURFACE_CONTAINER,
            )
            for n, p in enumerate(self.pages, start=1)
        ]

    def _render_summary(self) -> None:
        r = self.last_result
        if r is None:
            self.summary.content = t.card(
                ft.Column(
                    [
                        ft.Icon(ft.Icons.TIPS_AND_UPDATES_OUTLINED, color=ft.Colors.PRIMARY),
                        ft.Text("Tips for good photos", weight=ft.FontWeight.W_600),
                        t.muted("• Flat page, good light, no shadows across the writing."),
                        t.muted("• On answer sheets, keep all four corner squares in the photo."),
                        t.muted("• One photo per page; add pages in order."),
                    ],
                    spacing=t.SPACE_S,
                ),
                padding=t.SPACE_L,
            )
            return
        band_colour = t.STATUS_COLOURS["full" if r.percentage >= 70 else "partial" if r.percentage >= 50 else "zero"]
        pills: list[ft.Control] = []
        if r.needs_review_count:
            n = r.needs_review_count
            pills.append(
                t.pill(f"{n} question{'s' if n != 1 else ''} to review", t.STATUS_COLOURS["review"], icon=ft.Icons.FLAG)
            )
        else:
            pills.append(t.pill("Nothing flagged", t.STATUS_COLOURS["full"], icon=ft.Icons.CHECK_CIRCLE))
        pills.append(
            t.pill(
                "Answer sheets" if r.mode == "template" else "Ordinary pages",
                ft.Colors.PRIMARY,
                icon=ft.Icons.DESCRIPTION,
            )
        )
        warnings = [t.callout(w, t.STATUS_COLOURS["partial"], ft.Icons.WARNING_AMBER) for w in r.warnings]
        self.summary.content = t.card(
            ft.Column(
                [
                    ft.Row(
                        [
                            ft.Icon(ft.Icons.CHECK_CIRCLE, color=t.STATUS_COLOURS["full"]),
                            ft.Text("Graded", weight=ft.FontWeight.W_600),
                        ]
                    ),
                    ft.Text(display_name(r), theme_style=ft.TextThemeStyle.TITLE_LARGE),
                    ft.Row(
                        [
                            ft.Text(
                                f"{fmt_mark(r.final_total)} / {fmt_mark(r.max_total)}",
                                size=36,
                                weight=ft.FontWeight.W_700,
                            ),
                            ft.Column(
                                [
                                    ft.Text(f"{r.percentage:g}%", size=18, weight=ft.FontWeight.W_600),
                                    t.pill(f"Grade {r.grade_band}", band_colour),
                                ],
                                spacing=t.SPACE_XS,
                                tight=True,
                            ),
                        ],
                        spacing=t.SPACE_L,
                    ),
                    t.muted("Suggested marks — not final until you review them."),
                    ft.Row(pills, spacing=t.SPACE_S, wrap=True),
                    *warnings,
                    ft.Row(
                        [
                            t.primary_button("Open in Review", ft.Icons.RATE_REVIEW, self._on_open_review),
                            t.secondary_button("Grade another script", ft.Icons.ADD, self._on_clear),
                        ],
                        spacing=t.SPACE_S,
                        wrap=True,
                    ),
                ],
                spacing=t.SPACE_M,
            ),
            padding=t.SPACE_L,
        )

    # ------------------------------------------------------------------ actions

    def _remove_handler(self, index: int) -> Any:
        def handler(e: Any = None) -> None:
            if 0 <= index < len(self.pages):
                self.pages.pop(index)
            self.refresh()
            self.ctx.update()

        return handler

    async def _on_pick(self, e: Any = None) -> None:
        demo = Path.cwd() / "demo"
        try:
            paths = await self.ctx.pick_files(
                title="Choose the page photos for one student",
                extensions=IMAGE_EXTENSIONS,
                multiple=True,
                initial_directory=str(demo) if demo.is_dir() else None,
            )
        except Exception as exc:
            self.ctx.fail(exc)
            return
        if paths:
            self.pages.extend(p for p in paths if p not in self.pages)
            self.refresh()
            self.ctx.update()

    def _on_clear(self, e: Any = None) -> None:
        self.pages = []
        self.last_result = None
        self.student.value = ""
        self.ctx.cleanup_uploads()
        self.refresh()
        self.ctx.update()

    def _on_progress(self, stage: str, fraction: float) -> None:
        self.progress.value = fraction
        self.stage.value = f"{stage}… {fraction:.0%}"
        self.ctx.update()

    async def _on_grade(self, e: Any = None) -> None:
        if self.grading or not self.pages:
            return
        self.grading = True
        self.progress.value = None  # indeterminate until the first report
        self.stage.value = "Starting…"
        self.progress_box.visible = True
        self.refresh()
        self.ctx.update()
        progress = self.ctx.thread_safe(self._on_progress)
        try:
            result = await self.ctx.run_blocking(
                self.controller.grade_pages,
                list(self.pages),
                self.student.value or "",
                cast(Mode, self.mode.value or "auto"),
                progress,
            )
        except Exception as exc:
            self.ctx.fail(exc)
        else:
            self.last_result = result
            self.pages = []
            self.student.value = ""
            self.ctx.cleanup_uploads()
            flagged = result.needs_review_count
            self.ctx.notify(
                f"{display_name(result)} graded: {fmt_mark(result.final_total)} / {fmt_mark(result.max_total)}"
                + (f" — {flagged} to review." if flagged else ".")
            )
            self.ctx.state_changed()
        finally:
            self.grading = False
            self.progress_box.visible = False
            self.refresh()
            self.ctx.update()

    def _on_open_review(self, e: Any = None) -> None:
        if self.last_result is not None:
            with contextlib.suppress(KeyError):
                self.controller.select(self.last_result.script_id)
        self.ctx.navigate("review")


def build(controller: AppController, page_like: ft.Page | None = None) -> ft.Control:
    return GradeView(UiContext(controller, page_like)).build()
