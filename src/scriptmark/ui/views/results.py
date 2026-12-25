"""Results view: class table, summary figures and the export bundle."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

import flet as ft

from scriptmark.ui import theme as t
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController, fmt_mark


class ResultsView:
    name = "results"

    def __init__(self, ctx: UiContext) -> None:
        self.ctx = ctx
        self.root = ft.Container(expand=True, padding=t.SPACE_XL)

    @property
    def controller(self) -> AppController:
        return self.ctx.controller

    def build(self) -> ft.Control:
        self.refresh()
        return self.root

    def refresh(self) -> None:
        c = self.controller
        if c.key is None or not c.scripts:
            self.root.content = t.empty_state(
                ft.Icons.TABLE_CHART,
                "No results yet",
                "Grade a script and the class table will appear here.",
                t.primary_button("Go to Grade", ft.Icons.ARROW_FORWARD, lambda e: self.ctx.navigate("grade")),
            )
            return
        key = c.key
        rows = c.class_rows()
        summary = c.class_summary()
        pending = len(c.needing_review())
        tiles = ft.Row(
            [
                t.stat_tile("Scripts", str(summary["count"]), icon=ft.Icons.DESCRIPTION),
                t.stat_tile("Class average", f"{summary['mean_percentage']:.1f}%", icon=ft.Icons.INSIGHTS),
                t.stat_tile(
                    "Lowest – highest",
                    f"{summary['min_percentage']:g}–{summary['max_percentage']:g}%",
                    icon=ft.Icons.UNFOLD_MORE,
                ),
                t.stat_tile(
                    "Pass rate",
                    f"{summary['pass_rate']:.0%}",
                    icon=ft.Icons.EMOJI_EVENTS,
                    colour=t.STATUS_COLOURS["full"],
                ),
                t.stat_tile(
                    "Still to review",
                    str(pending),
                    icon=ft.Icons.FLAG if pending else ft.Icons.CHECK_CIRCLE,
                    colour=t.STATUS_COLOURS["review" if pending else "full"],
                ),
            ],
            spacing=t.SPACE_M,
            wrap=True,
        )
        qids = key.question_ids
        columns = [
            ft.DataColumn(ft.Text("Student")),
            *[ft.DataColumn(ft.Text(q), numeric=True) for q in qids],
            ft.DataColumn(ft.Text("Total"), numeric=True),
            ft.DataColumn(ft.Text("%"), numeric=True),
            ft.DataColumn(ft.Text("Grade")),
            ft.DataColumn(ft.Text("To review"), numeric=True),
            ft.DataColumn(ft.Text("Approved")),
        ]
        body: list[ft.DataRow] = []
        for r in rows:
            review = int(r["needs_review"])
            body.append(
                ft.DataRow(
                    cells=[
                        ft.DataCell(ft.Text(str(r["student"]), weight=ft.FontWeight.W_600)),
                        *[ft.DataCell(ft.Text(fmt_mark(r[q]) if r[q] != "" else "–")) for q in qids],
                        ft.DataCell(
                            ft.Text(f"{fmt_mark(r['total'])} / {fmt_mark(r['max'])}", weight=ft.FontWeight.W_600)
                        ),
                        ft.DataCell(ft.Text(f"{r['percentage']:g}")),
                        ft.DataCell(t.pill(str(r["grade"]), ft.Colors.PRIMARY)),
                        ft.DataCell(
                            t.pill(str(review), t.STATUS_COLOURS["review"], icon=ft.Icons.FLAG)
                            if review
                            else ft.Icon(ft.Icons.CHECK, size=16, color=t.STATUS_COLOURS["full"])
                        ),
                        ft.DataCell(
                            ft.Icon(
                                ft.Icons.CHECK_CIRCLE if r["approved"] == "yes" else ft.Icons.RADIO_BUTTON_UNCHECKED,
                                size=18,
                                color=t.STATUS_COLOURS["full"] if r["approved"] == "yes" else ft.Colors.OUTLINE,
                            )
                        ),
                    ]
                )
            )
        table = ft.DataTable(
            columns=columns,
            rows=body,
            heading_row_color=ft.Colors.SURFACE_CONTAINER,
            column_spacing=t.SPACE_L,
            data_row_max_height=48,
        )
        export = t.primary_button("Export bundle", ft.Icons.FOLDER_ZIP, self._on_export)
        hint = (
            f"{pending} question{'s' if pending != 1 else ''} still need review; exports use the AI's marks for those."
            if pending
            else "Every flagged question has been reviewed."
        )
        self.root.content = ft.Column(
            [
                ft.Row(
                    [
                        ft.Container(
                            t.heading("Results", f"{key.title} · marks are final once you have approved them"),
                            expand=True,
                        ),
                        export,
                    ],
                    vertical_alignment=ft.CrossAxisAlignment.START,
                ),
                tiles,
                t.callout(hint, t.STATUS_COLOURS["review" if pending else "full"], ft.Icons.INFO_OUTLINE),
                t.card(ft.Row([table], scroll=ft.ScrollMode.AUTO), padding=0),
                t.muted("The export holds a class spreadsheet, a summary, annotated pages and feedback per student."),
            ],
            spacing=t.SPACE_L,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

    async def _on_export(self, e: Any = None) -> None:
        try:
            if self.ctx.is_web:
                with tempfile.TemporaryDirectory(prefix="scriptmark-export-") as tmp_dir:
                    tmp = Path(tmp_dir)
                    folder = await self.ctx.run_blocking(self.controller.export, tmp / "scriptmark-results")
                    archive = await self.ctx.run_blocking(
                        shutil.make_archive, str(tmp / "scriptmark-results"), "zip", str(folder)
                    )
                    data = Path(archive).read_bytes()
                await self.ctx.save_file(
                    title="Save results",
                    file_name="scriptmark-results.zip",
                    extensions=["zip"],
                    data=data,
                )
                self.ctx.notify("Results downloaded as a zip file.")
                return
            parent = await self.ctx.pick_directory("Choose where to save the results")
            if parent is None:
                return
            target = parent / self.controller.default_export_dir().name
            folder = await self.ctx.run_blocking(self.controller.export, target)
            self.ctx.notify(f"Results saved to {folder}")
        except Exception as exc:
            self.ctx.fail(exc)
        finally:
            self.ctx.update()


def build(controller: AppController, page_like: ft.Page | None = None) -> ft.Control:
    return ResultsView(UiContext(controller, page_like)).build()
