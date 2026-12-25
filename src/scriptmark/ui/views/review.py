"""Review view: scripts on the left, the annotated page in the middle, one card per question on the right."""

from __future__ import annotations

import contextlib
from typing import Any

import flet as ft

from scriptmark.export import display_name
from scriptmark.models import QuestionGrade, ScriptResult
from scriptmark.ui import theme as t
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController, fmt_mark, question_status

LIST_WIDTH = 250
CARDS_WIDTH = 440


def parse_mark(text: str | None) -> float | None:
    """'' → None (clear); '2,5' → 2.5; anything else raises a friendly ValueError."""
    raw = (text or "").strip().replace(",", ".")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"“{text}” is not a number. Type a mark such as 2 or 1.5.") from None


class QuestionCard:
    """One question's controls. Edits update the header in place so a field being typed in never loses focus."""

    def __init__(self, view: ReviewView, result: ScriptResult, question_id: str) -> None:
        self.view = view
        self.script_id = result.script_id
        self.qid = question_id
        grade = result.grade(question_id)
        self.transcription = ft.TextField(
            label="What the AI read (fix it if it is wrong)",
            value=grade.transcription.text,
            multiline=True,
            min_lines=1,
            max_lines=6,
            text_size=14,
            on_focus=view.on_focus,
            on_blur=view.on_blur,
        )
        self.remark = t.secondary_button(
            "Re-mark", ft.Icons.REFRESH, self._on_remark, tooltip="Mark again using your text"
        )
        self.mark = ft.TextField(
            label="Final mark",
            value=fmt_mark(result.final_mark(question_id)),
            suffix=f"/ {fmt_mark(grade.max_marks)}",
            width=150,
            dense=True,
            keyboard_type=ft.KeyboardType.NUMBER,
            on_submit=self._on_mark,
            on_focus=view.on_focus,
            on_blur=self._on_mark_blur,
        )
        self.reset = ft.IconButton(
            ft.Icons.UNDO, tooltip="Go back to the AI's suggested mark", on_click=self._on_reset, icon_size=18
        )
        override = result.overrides.get(question_id)
        self.comment = ft.TextField(
            label="Comment for the student (optional)",
            value=override.comment if override else "",
            multiline=True,
            min_lines=1,
            max_lines=4,
            text_size=14,
            on_focus=view.on_focus,
            on_blur=self._on_comment_blur,
        )
        self.approve = ft.Switch(label="Approved", value=result.is_approved(question_id), on_change=self._on_approve)
        self.header = ft.Container()
        self.container = ft.Container(key=ft.ScrollKey(question_id), on_click=self._on_select)  # type: ignore[call-arg]
        self.update_summary(result)
        self.container.content = self._body(result, grade)

    # ------------------------------------------------------------------ rendering

    def _body(self, result: ScriptResult, g: QuestionGrade) -> ft.Control:
        prompt = ""
        key = self.view.controller.key
        if key is not None:
            prompt = key.question(self.qid).prompt
        parts: list[ft.Control] = [self.header]
        if prompt:
            parts.append(ft.Text(prompt, size=13, color=ft.Colors.ON_SURFACE_VARIANT, selectable=True))
        parts.append(self.transcription)
        read_pills: list[ft.Control] = [t.confidence_pill(g.transcription.confidence, "Reading")]
        if not g.transcription.legible:
            read_pills.append(t.pill("Hard to read", t.STATUS_COLOURS["partial"], icon=ft.Icons.VISIBILITY_OFF))
        if g.transcription.corrected_by_teacher:
            read_pills.append(t.pill("Corrected by you", ft.Colors.PRIMARY, icon=ft.Icons.EDIT))
        parts.append(
            ft.Row(
                [
                    ft.Row(read_pills, spacing=t.SPACE_S, wrap=True, expand=True),
                    self.remark,
                ],
                spacing=t.SPACE_S,
                vertical_alignment=ft.CrossAxisAlignment.CENTER,
            )
        )
        parts.append(
            ft.Row(
                [
                    ft.Text(
                        f"AI suggests {fmt_mark(g.awarded)} / {fmt_mark(g.max_marks)}",
                        weight=ft.FontWeight.W_600,
                        size=14,
                    ),
                    t.confidence_pill(g.confidence),
                ],
                spacing=t.SPACE_S,
                wrap=True,
            )
        )
        for reason in g.review_reasons:
            parts.append(t.callout(reason, t.STATUS_COLOURS["review"], ft.Icons.FLAG))
        for line in g.feedback:
            parts.append(ft.Text(f"• {line}", size=13, selectable=True))
        for c in g.criteria:
            parts.append(
                ft.Row(
                    [
                        ft.Icon(
                            ft.Icons.CHECK if c.awarded >= c.max_marks - 1e-9 else ft.Icons.REMOVE,
                            size=14,
                            color=t.STATUS_COLOURS["full" if c.awarded >= c.max_marks - 1e-9 else "partial"],
                        ),
                        ft.Text(c.description, size=13, expand=True, tooltip=c.evidence or None),
                        ft.Text(f"{fmt_mark(c.awarded)}/{fmt_mark(c.max_marks)}", size=13, weight=ft.FontWeight.W_600),
                    ],
                    spacing=t.SPACE_S,
                )
            )
        parts.append(ft.Divider(height=1))
        parts.append(ft.Row([self.mark, self.reset, ft.Container(expand=True), self.approve], spacing=t.SPACE_S))
        parts.append(self.comment)
        return ft.Column(parts, spacing=t.SPACE_S, tight=True)

    def update_summary(self, result: ScriptResult) -> None:
        """Refresh everything that depends on marks/approval, leaving the text fields alone."""
        status = question_status(result, self.qid)
        grade = result.grade(self.qid)
        current = self.view.current_qid == self.qid and self.view.controller.selected_script_id == self.script_id
        self.header.content = ft.Row(
            [
                ft.Text(self.qid, theme_style=ft.TextThemeStyle.TITLE_MEDIUM, weight=ft.FontWeight.W_700),
                t.status_pill(status),
                ft.Container(expand=True),
                ft.Text(
                    f"{fmt_mark(result.final_mark(self.qid))} / {fmt_mark(grade.max_marks)}",
                    size=18,
                    weight=ft.FontWeight.W_700,
                ),
            ],
            spacing=t.SPACE_S,
        )
        override = result.overrides.get(self.qid)
        self.reset.visible = bool(override and override.awarded is not None)
        self.approve.value = result.is_approved(self.qid)
        self.container.padding = t.SPACE_M
        self.container.border_radius = t.RADIUS
        self.container.bgcolor = ft.Colors.SURFACE_CONTAINER_LOW
        self.container.border = ft.Border.all(
            2 if current else 1,
            ft.Colors.PRIMARY if current else t.tint(t.STATUS_COLOURS[status], 0.55),
        )

    # ------------------------------------------------------------------ handlers

    def _on_select(self, e: Any = None) -> None:
        self.view.focus_question(self.script_id, self.qid)

    def _on_remark(self, e: Any = None) -> Any:
        return self.view.remark(self.script_id, self.qid, self.transcription.value or "")

    def _on_mark(self, e: Any = None) -> None:
        self.view.change_mark(self, self.mark.value)

    def _on_mark_blur(self, e: Any = None) -> None:
        self.view.on_blur()
        self.view.change_mark(self, self.mark.value)

    def _on_reset(self, e: Any = None) -> None:
        self.view.change_mark(self, None, force=True)

    def _on_comment_blur(self, e: Any = None) -> None:
        self.view.on_blur()
        self.view.change_comment(self, self.comment.value or "")

    def _on_approve(self, e: Any = None) -> None:
        self.view.approve(self, bool(self.approve.value))


class ReviewView:
    name = "review"

    def __init__(self, ctx: UiContext) -> None:
        self.ctx = ctx
        self.current_qid: str | None = None
        self.page_index = 0
        self.cards: dict[str, QuestionCard] = {}
        self._rendered: dict[str, list[bytes]] = {}  # script_id → annotated page PNGs
        self._render_token = 0
        self._shown_script: str | None = None
        self.root = ft.Container(expand=True, padding=t.SPACE_L)
        self.list_column = ft.Column(spacing=t.SPACE_XS, scroll=ft.ScrollMode.AUTO, expand=True)
        self.image_holder = ft.Container(expand=True, alignment=ft.Alignment.CENTER)
        self.page_bar = ft.Row(spacing=t.SPACE_S, alignment=ft.MainAxisAlignment.CENTER)
        self.cards_column = ft.Column(spacing=t.SPACE_M, scroll=ft.ScrollMode.AUTO, expand=True)
        self.title = ft.Text("", theme_style=ft.TextThemeStyle.TITLE_LARGE, weight=ft.FontWeight.W_600)
        self.total = ft.Text("", size=14, color=ft.Colors.ON_SURFACE_VARIANT)
        self.next_button = t.primary_button("Next needing review", ft.Icons.SKIP_NEXT, self._on_next)
        self.approve_button = t.secondary_button(
            "Approve all confident",
            ft.Icons.DONE_ALL,
            self._on_approve_all,
            tooltip="Approve every question the AI did not flag",
        )

    @property
    def controller(self) -> AppController:
        return self.ctx.controller

    def build(self) -> ft.Control:
        self.refresh()
        return self.root

    # ------------------------------------------------------------------ focus helpers

    def on_focus(self, e: Any = None) -> None:
        self.ctx.text_editing = True

    def on_blur(self, e: Any = None) -> None:
        self.ctx.text_editing = False

    def on_key(self, key: str) -> bool:
        """Single-key shortcuts (ignored while typing). Returns True when handled."""
        if self.ctx.text_editing:
            return False
        k = key.upper()
        if k == "A":
            self.approve_current()
            return True
        if k == "N":
            self._on_next()
            return True
        return False

    # ------------------------------------------------------------------ rendering

    def refresh(self) -> None:
        c = self.controller
        if c.key is None:
            self.root.content = t.empty_state(
                ft.Icons.ASSIGNMENT,
                "No answer key yet",
                "Load an answer key and grade a script, then come back here to check the marks.",
                t.primary_button("Go to Assessment", ft.Icons.ARROW_FORWARD, lambda e: self.ctx.navigate("assessment")),
            )
            return
        if not c.scripts:
            self.root.content = t.empty_state(
                ft.Icons.RATE_REVIEW,
                "Nothing to review yet",
                "Grade a script and it will appear here for you to check.",
                t.primary_button("Go to Grade", ft.Icons.ARROW_FORWARD, lambda e: self.ctx.navigate("grade")),
            )
            return
        if c.selected_script is None:
            c.select(c.scripts[0].script_id)
        self._render_list()
        self._show_script()
        self.root.content = self._layout()

    def _layout(self) -> ft.Control:
        pending = len(self.controller.needing_review())
        self.next_button.disabled = pending == 0
        self.next_button.content = f"Next needing review ({pending})" if pending else "Next needing review"
        top = ft.Row(
            [
                ft.Column([self.title, self.total], spacing=0, tight=True),
                ft.Container(expand=True),
                t.muted("Keys: A approve · N next", size=12),
                self.approve_button,
                self.next_button,
            ],
            spacing=t.SPACE_M,
            vertical_alignment=ft.CrossAxisAlignment.CENTER,
        )
        left = ft.Container(
            ft.Column(
                [ft.Text("Scripts", weight=ft.FontWeight.W_600), self.list_column],
                spacing=t.SPACE_S,
                expand=True,
            ),
            width=LIST_WIDTH,
        )
        centre = t.card(
            ft.Column([self.page_bar, self.image_holder], spacing=t.SPACE_S, expand=True),
            padding=t.SPACE_S,
        )
        centre.expand = True
        return ft.Column(
            [
                top,
                ft.Row(
                    [left, centre, ft.Container(self.cards_column, width=CARDS_WIDTH)],
                    spacing=t.SPACE_M,
                    expand=True,
                    vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                ),
            ],
            spacing=t.SPACE_M,
            expand=True,
        )

    def _render_list(self) -> None:
        tiles: list[ft.Control] = []
        selected = self.controller.selected_script_id
        for s in self.controller.scripts:
            n = s.needs_review_count
            trailing: ft.Control = (
                t.pill(str(n), t.STATUS_COLOURS["review"], icon=ft.Icons.FLAG, tooltip=f"{n} to review")
                if n
                else ft.Icon(
                    ft.Icons.CHECK_CIRCLE, size=18, color=t.STATUS_COLOURS["full"], tooltip="Nothing left to review"
                )
            )
            tiles.append(
                ft.ListTile(
                    title=ft.Text(
                        display_name(s), max_lines=1, overflow=ft.TextOverflow.ELLIPSIS, weight=ft.FontWeight.W_600
                    ),
                    subtitle=ft.Text(
                        f"{fmt_mark(s.final_total)} / {fmt_mark(s.max_total)} · {s.percentage:g}%", size=12
                    ),
                    trailing=trailing,
                    selected=s.script_id == selected,
                    selected_tile_color=ft.Colors.PRIMARY_CONTAINER,
                    shape=ft.RoundedRectangleBorder(radius=10),
                    on_click=self._select_handler(s.script_id),
                )
            )
        self.list_column.controls = tiles

    def _show_script(self, question_id: str | None = None) -> None:
        """(Re)build the title, question cards and page image for the selected script."""
        result = self.controller.selected_script
        if result is None:
            return
        if self._shown_script != result.script_id:
            self.page_index = 0
            self.current_qid = question_id
            self._shown_script = result.script_id
        elif question_id is not None:
            self.current_qid = question_id
        order = {qid: n for n, qid in enumerate(self.controller.key.question_ids)} if self.controller.key else {}
        qids = sorted((g.question_id for g in result.grades), key=lambda q: order.get(q, len(order)))
        if self.current_qid not in qids:
            pending = [q for s, q in self.controller.needing_review() if s == result.script_id]
            self.current_qid = pending[0] if pending else (qids[0] if qids else None)
        if self.current_qid is not None and result.script_id in self._rendered:
            self._sync_page_for(result, self.current_qid)
        self.title.value = display_name(result)
        self._update_total(result)
        self.cards = {qid: QuestionCard(self, result, qid) for qid in qids}
        self.cards_column.controls = [self.cards[q].container for q in qids]
        self._set_image_loading()
        self.ctx.spawn(self._load_image)

    def _update_total(self, result: ScriptResult) -> None:
        left = sum(1 for g in result.grades if g.needs_review and not result.is_approved(g.question_id))
        flagged = f" · {left} to review" if left else " · all checked"
        self.total.value = (
            f"{fmt_mark(result.final_total)} / {fmt_mark(result.max_total)} ({result.percentage:g}%){flagged}"
        )

    def _set_image_loading(self) -> None:
        sid = self.controller.selected_script_id
        if sid in self._rendered:
            self._show_image()
        else:
            self.image_holder.content = ft.ProgressRing()
            self.page_bar.controls = []

    def _show_image(self) -> None:
        pages = self._rendered.get(self.controller.selected_script_id or "", [])
        if not pages:
            self.image_holder.content = t.empty_state(
                ft.Icons.IMAGE_NOT_SUPPORTED, "No page image", "The photos for this script are not available."
            )
            self.page_bar.controls = []
            return
        self.page_index = min(max(self.page_index, 0), len(pages) - 1)
        self.image_holder.content = ft.InteractiveViewer(
            content=ft.Image(src=pages[self.page_index], fit=ft.BoxFit.CONTAIN, gapless_playback=True),
            min_scale=0.5,
            max_scale=6,
            expand=True,
        )
        self.page_bar.controls = [
            ft.IconButton(
                ft.Icons.CHEVRON_LEFT,
                tooltip="Previous page",
                on_click=self._page_handler(-1),
                disabled=self.page_index == 0,
            ),
            ft.Text(f"Page {self.page_index + 1} of {len(pages)}", size=13),
            ft.IconButton(
                ft.Icons.CHEVRON_RIGHT,
                tooltip="Next page",
                on_click=self._page_handler(1),
                disabled=self.page_index >= len(pages) - 1,
            ),
            t.muted("Scroll or pinch to zoom, drag to move", size=12),
        ]

    async def _load_image(self) -> None:
        """Render the annotated pages off the UI thread; stale renders are dropped."""
        sid = self.controller.selected_script_id
        if sid is None:
            return
        self._render_token += 1
        token = self._render_token
        if sid not in self._rendered:
            try:
                pages = await self.ctx.run_blocking(self.controller.annotated_pages, sid)
            except Exception as exc:
                self.ctx.fail(exc)
                pages = []
            if token != self._render_token or sid != self.controller.selected_script_id:
                return
            self._rendered[sid] = pages
        result = self.controller.selected_script
        if result is not None and self.current_qid is not None:
            self._sync_page_for(result, self.current_qid)
        self._show_image()
        self.ctx.update()

    # ------------------------------------------------------------------ navigation

    def _select_handler(self, script_id: str) -> Any:
        def handler(e: Any = None) -> None:
            self.open_script(script_id)

        return handler

    def _page_handler(self, delta: int) -> Any:
        def handler(e: Any = None) -> None:
            self.page_index += delta
            self._show_image()
            self.ctx.update()

        return handler

    def open_script(self, script_id: str, question_id: str | None = None) -> None:
        try:
            self.controller.select(script_id)
        except KeyError:
            return
        self._render_list()
        self._show_script(question_id)
        self.ctx.update()
        if question_id is not None:
            self._reveal(question_id)

    def focus_question(self, script_id: str, question_id: str) -> None:
        if self.current_qid == question_id:
            return
        self.current_qid = question_id
        result = self.controller.selected_script
        if result is not None:
            for card in self.cards.values():
                card.update_summary(result)
        self._jump_to_page(question_id)
        self.ctx.update()

    def _sync_page_for(self, result: ScriptResult, question_id: str) -> bool:
        try:
            box = result.grade(question_id).transcription.bbox
        except KeyError:
            return False
        if (
            box is not None
            and box.page != self.page_index
            and sid_has_pages(self._rendered, result.script_id, box.page)
        ):
            self.page_index = box.page
            return True
        return False

    def _jump_to_page(self, question_id: str) -> None:
        result = self.controller.selected_script
        if result is not None and self._sync_page_for(result, question_id):
            self._show_image()

    def _reveal(self, question_id: str) -> None:
        self.ctx.spawn(self._scroll_task(question_id))

    def _scroll_task(self, question_id: str) -> Any:
        async def go() -> None:
            with contextlib.suppress(Exception):
                await self.cards_column.scroll_to(scroll_key=question_id, duration=300)

        return go

    # ------------------------------------------------------------------ actions

    def _after_change(self, script_id: str, *, redraw_image: bool = True) -> None:
        """Marks or approvals changed: refresh badges, headers, totals and the page colours."""
        result = self.controller.script(script_id)
        if redraw_image:
            self._rendered.pop(script_id, None)
        self._render_list()
        for card in self.cards.values():
            card.update_summary(result)
        self._update_total(result)
        pending = len(self.controller.needing_review())
        self.next_button.disabled = pending == 0
        self.next_button.content = f"Next needing review ({pending})" if pending else "Next needing review"
        if redraw_image:
            self.ctx.spawn(self._load_image)
        self.ctx.state_changed()
        self.ctx.update()

    def change_mark(self, card: QuestionCard, text: str | None, *, force: bool = False) -> None:
        result = self.controller.script(card.script_id)
        try:
            value = None if force else parse_mark(text)
            if not force:
                if value is None:
                    force = True  # an emptied field means "use the AI's mark"
                elif abs(value - result.final_mark(card.qid)) < 1e-9:
                    return  # nothing changed
            self.controller.set_mark(card.script_id, card.qid, value)
        except Exception as exc:
            self.ctx.fail(exc)
            card.mark.value = fmt_mark(result.final_mark(card.qid))
            self.ctx.update()
            return
        updated = self.controller.script(card.script_id)
        card.mark.value = fmt_mark(updated.final_mark(card.qid))
        self._after_change(card.script_id)

    def change_comment(self, card: QuestionCard, text: str) -> None:
        result = self.controller.script(card.script_id)
        override = result.overrides.get(card.qid)
        if text.strip() == (override.comment if override else ""):
            return
        try:
            self.controller.set_comment(card.script_id, card.qid, text)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        self._after_change(card.script_id, redraw_image=False)

    def approve(self, card: QuestionCard, approved: bool) -> None:
        try:
            self.controller.approve(card.script_id, card.qid, approved)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        self._after_change(card.script_id)

    def approve_current(self) -> None:
        sid, qid = self.controller.selected_script_id, self.current_qid
        if sid is None or qid is None or qid not in self.cards:
            return
        try:
            self.controller.approve(sid, qid, True)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        self._after_change(sid)
        nxt = self.controller.next_needing_review((sid, qid))
        if nxt is not None:
            self.open_script(*nxt)

    async def remark(self, script_id: str, question_id: str, text: str) -> None:
        card = self.cards.get(question_id)
        if card is not None:
            card.remark.disabled = True
            card.remark.content = "Marking…"
            self.ctx.update()
        try:
            await self.ctx.run_blocking(self.controller.regrade, script_id, question_id, text)
        except Exception as exc:
            self.ctx.fail(exc)
        else:
            self.ctx.notify(f"Question {question_id} marked again from your text.")
            self._rendered.pop(script_id, None)
            if self.controller.selected_script_id == script_id:
                result = self.controller.script(script_id)
                self.cards[question_id] = QuestionCard(self, result, question_id)
                self.cards_column.controls = [
                    self.cards[g.question_id].container if g.question_id in self.cards else ft.Container()
                    for g in sorted(result.grades, key=lambda g: self._order(g.question_id))
                ]
                self._after_change(script_id)
        finally:
            if card is not None:
                card.remark.disabled = False
                card.remark.content = "Re-mark"
            self.ctx.update()

    def _order(self, qid: str) -> int:
        key = self.controller.key
        return key.question_ids.index(qid) if key and qid in key.question_ids else 0

    def _on_next(self, e: Any = None) -> None:
        sid = self.controller.selected_script_id
        after = (sid, self.current_qid) if sid and self.current_qid else None
        nxt = self.controller.next_needing_review(after)
        if nxt is None:
            self.ctx.notify("Everything has been checked. Nothing left to review.")
            return
        if nxt[0] != sid:
            self.open_script(*nxt)
        else:
            self._go_to(nxt[1])

    def _go_to(self, question_id: str) -> None:
        sid = self.controller.selected_script_id
        if sid is None:
            return
        self.current_qid = question_id
        result = self.controller.script(sid)
        for card in self.cards.values():
            card.update_summary(result)
        self._jump_to_page(question_id)
        self.ctx.update()
        self._reveal(question_id)

    def _on_approve_all(self, e: Any = None) -> None:
        sid = self.controller.selected_script_id
        if sid is None:
            return
        try:
            n = self.controller.approve_all_confident(sid)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        self.ctx.notify(
            f"Approved {n} confident question{'s' if n != 1 else ''}. Flagged ones still need you."
            if n
            else "Nothing new to approve — the rest are flagged for you."
        )
        self._after_change(sid)


def sid_has_pages(rendered: dict[str, list[bytes]], script_id: str, page: int) -> bool:
    return 0 <= page < len(rendered.get(script_id, []))


def build(controller: AppController, page_like: ft.Page | None = None) -> ft.Control:
    return ReviewView(UiContext(controller, page_like)).build()
