"""Every view builds its root control without a running page, in empty and populated states."""

from __future__ import annotations

from pathlib import Path

import flet as ft
import pytest

from fakes import FakeProvider
from scriptmark.config import Settings
from scriptmark.store import SessionStore
from scriptmark.ui.app import AppShell
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController
from scriptmark.ui.views import assessment, grade, results, review, settings

from .test_controller import flagged_result, small_key

VIEWS = [assessment, grade, review, results, settings]


@pytest.fixture
def empty(tmp_path: Path) -> AppController:
    cfg = Settings(provider="nvidia", api_key="k", cache_dir=tmp_path / "c", data_dir=tmp_path / "d")
    return AppController(SessionStore(tmp_path / "d" / "s.db"), cfg, provider_factory=lambda s: FakeProvider([]))


@pytest.fixture
def populated(empty: AppController) -> AppController:
    key = small_key()
    a = empty.store.create_assessment(key)
    for i, flags in enumerate([{"A"}, set()]):
        empty.store.add_script(a.assessment_id, flagged_result(key, flags, f"S{i}"))
    empty.open_assessment(a.assessment_id)
    return empty


@pytest.mark.parametrize("module", VIEWS, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_builds_empty(module: object, empty: AppController) -> None:
    assert isinstance(module.build(empty), ft.Control)  # type: ignore[attr-defined]


@pytest.mark.parametrize("module", VIEWS, ids=lambda m: m.__name__.rsplit(".", 1)[-1])
def test_builds_populated(module: object, populated: AppController) -> None:
    assert isinstance(module.build(populated), ft.Control)  # type: ignore[attr-defined]


def test_review_cards_and_shortcuts(populated: AppController) -> None:
    view = review.ReviewView(UiContext(populated))
    view.build()
    assert set(view.cards) == {"A", "B", "C"}
    assert view.current_qid == "A"  # first flagged question
    assert view.on_key("a")
    assert populated.script(populated.scripts[0].script_id).is_approved("A")
    view.ctx.text_editing = True
    assert not view.on_key("n")


def test_review_mark_edit_validates(populated: AppController) -> None:
    ctx = UiContext(populated)
    view = review.ReviewView(ctx)
    view.build()
    card = view.cards["A"]
    view.change_mark(card, "99")
    assert ctx.messages and ctx.messages[-1][1] is True
    view.change_mark(card, "1,5")
    assert populated.selected_script is not None
    assert populated.selected_script.final_mark("A") == 1.5
    view.change_mark(card, "")  # cleared
    assert populated.selected_script.final_mark("A") == 0


def test_shell_builds_and_navigates(populated: AppController) -> None:
    shell = AppShell(None, populated)
    assert shell.current == "review"
    for name in shell.names:
        shell.navigate(name)
        assert shell.content.content is shell.views[name].root
    assert shell.rail.destinations[2].badge is not None


def test_shell_demo_banner(tmp_path: Path, empty: AppController) -> None:
    empty.settings = empty.settings.model_copy(update={"provider": "replay"})
    shell = AppShell(None, empty)
    assert shell.banner.visible


def test_review_sidebar_count_not_double_subtracted(empty: AppController) -> None:
    key = small_key()
    a = empty.store.create_assessment(key)
    empty.store.add_script(a.assessment_id, flagged_result(key, {"A", "B"}, "S1"))
    empty.open_assessment(a.assessment_id)
    sid = empty.scripts[0].script_id
    empty.approve(sid, "A", True)
    assert empty.script(sid).needs_review_count == 1
    view = review.ReviewView(UiContext(empty))
    view.build()
    tile = view.list_column.controls[0]
    assert isinstance(tile, ft.ListTile)
    # Trailing control must still be a Container review pill ("1"), not a green checkmark Icon.
    assert isinstance(tile.trailing, ft.Container)


def test_review_open_script_preserves_question_and_scroll_key(empty: AppController) -> None:
    key = small_key()
    a = empty.store.create_assessment(key)
    empty.store.add_script(a.assessment_id, flagged_result(key, {"A"}, "S1"))
    empty.store.add_script(a.assessment_id, flagged_result(key, {"A", "B"}, "S2"))
    empty.open_assessment(a.assessment_id)
    view = review.ReviewView(UiContext(empty))
    view.build()
    s2 = empty.scripts[1].script_id
    view.open_script(s2, "B")
    assert view.current_qid == "B"
    assert isinstance(view.cards["B"].container.key, ft.ScrollKey)


def test_settings_view_does_not_leak_key_across_providers(empty: AppController) -> None:
    view = settings.SettingsView(UiContext(empty))
    view.build()
    assert view.api_key.value == ""
    view.provider.value = "openai"
    view._on_provider()
    view._on_save()
    assert empty.settings.provider == "openai"
    assert empty.settings.api_key is None


def test_grade_view_clears_stale_result_on_assessment_switch(empty: AppController) -> None:
    key = small_key()
    a1 = empty.store.create_assessment(key)
    a2 = empty.store.create_assessment(key)
    empty.open_assessment(a1.assessment_id)
    view = grade.GradeView(UiContext(empty))
    view.build()
    view.last_result = flagged_result(key, set(), "Old")
    empty.open_assessment(a2.assessment_id)
    view.refresh()
    assert view.last_result is None
