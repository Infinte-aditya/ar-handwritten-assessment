"""Assessment view: load an answer key, see how each question is marked, print answer sheets."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import flet as ft

from scriptmark.export import safe_filename
from scriptmark.models import AnswerKey
from scriptmark.ui import theme as t
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController, fmt_mark

KEY_EXTENSIONS = ["json", "yaml", "yml"]


def demo_keys(cwd: Path | None = None) -> list[Path]:
    folder = (cwd or Path.cwd()) / "demo" / "keys"
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower().lstrip(".") in KEY_EXTENSIONS)


class AssessmentView:
    name = "assessment"

    def __init__(self, ctx: UiContext) -> None:
        self.ctx = ctx
        self.root = ft.Container(expand=True, padding=t.SPACE_XL)

    @property
    def controller(self) -> AppController:
        return self.ctx.controller

    def build(self) -> ft.Control:
        self.refresh()
        return self.root

    # ------------------------------------------------------------------ rendering

    def refresh(self) -> None:
        key = self.controller.key
        self.root.content = self._empty() if key is None else self._loaded(key)

    def _saved_picker(self) -> ft.Control | None:
        assessments = self.controller.list_assessments()
        if not assessments:
            return None
        current = self.controller.assessment.assessment_id if self.controller.assessment else None
        return ft.Dropdown(
            label="Open a saved assessment",
            value=current,
            width=360,
            options=[
                ft.DropdownOption(key=a.assessment_id, text=f"{a.title}  ·  {a.created_at.astimezone():%d %b %Y}")
                for a in reversed(assessments)
            ],
            on_select=self._on_open_saved,
        )

    def _empty(self) -> ft.Control:
        actions: list[ft.Control] = [
            t.primary_button("Load answer key…", ft.Icons.UPLOAD_FILE, self._on_load_key),
        ]
        demos = demo_keys()
        if demos:
            actions.append(
                t.secondary_button("Use the demo answer key", ft.Icons.SCIENCE, self._demo_handler(demos[0]))
            )
        saved = self._saved_picker()
        column: list[ft.Control] = [
            t.empty_state(
                ft.Icons.ASSIGNMENT,
                "Load an answer key to start",
                "An answer key lists each question, its marks and how it should be marked (JSON or YAML file).",
                ft.Row(actions, spacing=t.SPACE_M, alignment=ft.MainAxisAlignment.CENTER, tight=True),
            )
        ]
        if saved is not None:
            column.append(ft.Row([saved], alignment=ft.MainAxisAlignment.CENTER))
        return ft.Column(column, expand=True, horizontal_alignment=ft.CrossAxisAlignment.CENTER)

    def _loaded(self, key: AnswerKey) -> ft.Control:
        n = len(key.questions)
        parts = [
            p for p in (key.subject, f"{n} question{'s' if n != 1 else ''}", f"{fmt_mark(key.total_marks)} marks") if p
        ]
        header = ft.Row(
            [
                ft.Container(t.heading(key.title, "  ·  ".join(parts)), expand=True),
                t.secondary_button("Load another key…", ft.Icons.UPLOAD_FILE, self._on_load_key),
                t.primary_button("Download answer sheets (PDF)", ft.Icons.PICTURE_AS_PDF, self._on_sheets),
            ],
            spacing=t.SPACE_M,
            vertical_alignment=ft.CrossAxisAlignment.START,
        )
        saved = self._saved_picker()
        tip = t.callout(
            "Print the answer sheets for the most reliable reading (each answer has its own box), "
            "or photograph ordinary paper — both work. Then go to Grade.",
            ft.Colors.PRIMARY,
            ft.Icons.LIGHTBULB_OUTLINE,
        )
        go = t.secondary_button("Go to Grade", ft.Icons.ARROW_FORWARD, lambda e: self.ctx.navigate("grade"))
        rows = [
            ft.DataRow(
                cells=[
                    ft.DataCell(ft.Text(q.id, weight=ft.FontWeight.W_600)),
                    ft.DataCell(
                        ft.Container(
                            ft.Text(q.prompt or "—", max_lines=2, overflow=ft.TextOverflow.ELLIPSIS), width=520
                        )
                    ),
                    ft.DataCell(t.pill(t.SCHEME_LABELS.get(q.scheme, q.scheme), ft.Colors.PRIMARY)),
                    ft.DataCell(ft.Text(fmt_mark(q.marks))),
                    ft.DataCell(t.muted(self._answer_summary(q), max_lines=2, overflow=ft.TextOverflow.ELLIPSIS)),
                ]
            )
            for q in key.questions
        ]
        table = ft.DataTable(
            columns=[
                ft.DataColumn(ft.Text("Question")),
                ft.DataColumn(ft.Text("Prompt")),
                ft.DataColumn(ft.Text("How it is marked")),
                ft.DataColumn(ft.Text("Marks"), numeric=True),
                ft.DataColumn(ft.Text("Expected answer")),
            ],
            rows=rows,
            heading_row_color=ft.Colors.SURFACE_CONTAINER,
            border_radius=t.RADIUS,
            data_row_max_height=64,
            column_spacing=t.SPACE_L,
        )
        body: list[ft.Control] = [header]
        if saved is not None:
            body.append(saved)
        body += [
            ft.Row([ft.Container(tip, expand=True), go], spacing=t.SPACE_M),
            t.card(ft.Row([table], scroll=ft.ScrollMode.AUTO), padding=0),
        ]
        return ft.Column(body, spacing=t.SPACE_L, scroll=ft.ScrollMode.AUTO, expand=True)

    @staticmethod
    def _answer_summary(q: Any) -> str:
        scheme = q.scheme
        if scheme == "exact":
            return " / ".join(q.accepted_answers)
        if scheme == "choice":
            return " / ".join(q.accepted_answers)
        if scheme == "numeric":
            unit = f" {q.unit}" if q.unit else ""
            tol = f" (± {q.tolerance:g})" if q.tolerance else ""
            return f"{q.answer:g}{unit}{tol}"
        if scheme == "keywords":
            return "; ".join(kp.point for kp in q.key_points)
        if scheme == "rubric":
            return "; ".join(f"{c.description} ({c.marks:g})" for c in q.criteria)
        return ""

    # ------------------------------------------------------------------ actions

    def _after_change(self) -> None:
        self.refresh()
        self.ctx.state_changed()
        self.ctx.update()

    async def _load(self, path: Path) -> None:
        try:
            assessment = await self.ctx.run_blocking(self.controller.load_key, path)
        except Exception as e:
            self.ctx.fail(e)
            self.ctx.update()
            return
        self.ctx.notify(f"Loaded “{assessment.title}”. You can now grade scripts.")
        self._after_change()

    async def _on_load_key(self, e: Any = None) -> None:
        try:
            paths = await self.ctx.pick_files(title="Choose an answer key", extensions=KEY_EXTENSIONS, multiple=False)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        if paths:
            await self._load(paths[0])

    def _demo_handler(self, path: Path) -> Any:
        async def handler(e: Any = None) -> None:
            await self._load(path)

        return handler

    async def _on_open_saved(self, e: Any) -> None:
        assessment_id = e.control.value
        if not assessment_id:
            return
        try:
            await self.ctx.run_blocking(self.controller.open_assessment, assessment_id)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        self._after_change()

    async def _on_sheets(self, e: Any = None) -> None:
        key = self.controller.key
        if key is None:
            return
        name = f"{safe_filename(key.title)}_answer_sheets.pdf"
        try:
            if self.ctx.is_web:
                with tempfile.TemporaryDirectory(prefix="scriptmark-") as tmp_dir:
                    tmp = Path(tmp_dir) / name
                    await self.ctx.run_blocking(self.controller.write_sheets, tmp)
                    data = tmp.read_bytes()
                await self.ctx.save_file(title="Save answer sheets", file_name=name, extensions=["pdf"], data=data)
                self.ctx.notify("Answer sheets downloaded.")
                return
            target = await self.ctx.save_file(title="Save answer sheets", file_name=name, extensions=["pdf"])
            if target is None:
                return
            if target.suffix.lower() != ".pdf":
                target = target.with_suffix(".pdf")
            await self.ctx.run_blocking(self.controller.write_sheets, target)
            self.ctx.notify(f"Answer sheets saved to {target}")
        except Exception as exc:
            self.ctx.fail(exc)
        finally:
            self.ctx.update()


def build(controller: AppController, page_like: ft.Page | None = None) -> ft.Control:
    return AssessmentView(UiContext(controller, page_like)).build()
