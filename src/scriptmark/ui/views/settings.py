"""Settings view: which AI model to use, demo mode, speed. The API key is kept in memory only."""

from __future__ import annotations

from typing import Any

import flet as ft

from scriptmark.config import DEFAULT_BASE_URLS, DEFAULT_MODELS
from scriptmark.ui import theme as t
from scriptmark.ui.context import UiContext
from scriptmark.ui.controller import AppController

PROVIDERS: list[tuple[str, str]] = [
    ("nvidia", "NVIDIA"),
    ("openrouter", "OpenRouter"),
    ("openai", "OpenAI"),
    ("anthropic", "Anthropic"),
    ("openai-compatible", "Other (OpenAI-compatible)"),
]


class SettingsView:
    name = "settings"

    def __init__(self, ctx: UiContext) -> None:
        self.ctx = ctx
        self.root = ft.Container(expand=True, padding=t.SPACE_XL)
        self.demo = ft.Switch(
            label="Demo mode (use recorded AI responses, no internet or key needed)", on_change=self._on_demo
        )
        self.provider = ft.Dropdown(
            label="AI provider",
            width=320,
            options=[ft.DropdownOption(key=k, text=v) for k, v in PROVIDERS],
            on_select=self._on_provider,
        )
        self.model = ft.TextField(label="Model", width=420, on_focus=self._focus, on_blur=self._blur)
        self.base_url = ft.TextField(label="Base URL", width=420, on_focus=self._focus, on_blur=self._blur)
        self.api_key = ft.TextField(
            label="API key",
            password=True,
            can_reveal_password=True,
            width=420,
            helper="Kept in memory only. It is never saved to disk, so you will enter it again next time.",
            on_focus=self._focus,
            on_blur=self._blur,
        )
        self.concurrency = ft.Slider(min=1, max=8, divisions=7, label="{value}", on_change=self._on_concurrency)
        self.concurrency_text = t.muted("", size=13)
        self.fields = ft.Column(spacing=t.SPACE_M)
        self.status = ft.Container()

    @property
    def controller(self) -> AppController:
        return self.ctx.controller

    def build(self) -> ft.Control:
        self.refresh()
        return self.root

    def _focus(self, e: Any = None) -> None:
        self.ctx.text_editing = True

    def _blur(self, e: Any = None) -> None:
        self.ctx.text_editing = False

    # ------------------------------------------------------------------ rendering

    def refresh(self) -> None:
        c = self.controller
        s = c.settings
        provider = s.provider if s.provider != "replay" else c.real_provider
        self.demo.value = c.demo_mode
        self.provider.value = provider
        self.model.value = s.model or ""
        self.model.hint_text = DEFAULT_MODELS.get(provider, "model name")
        self.base_url.value = s.base_url or ""
        self.base_url.hint_text = DEFAULT_BASE_URLS.get(provider, "https://…/v1")
        self.api_key.value = ""
        self.api_key.hint_text = (
            "Key is set (leave blank to keep, or enter a new key)" if s.api_key else "Paste your API key"
        )
        self.concurrency.value = min(max(s.max_concurrency, 1), 8)
        self.concurrency_text.value = self._concurrency_label(int(self.concurrency.value))
        self._apply_demo(c.demo_mode)
        has_key = s.api_key is not None
        if c.demo_mode:
            self.status.content = t.callout(
                "Demo mode is on: only the bundled demo scripts have recorded answers.", t.STATUS_COLOURS["partial"]
            )
        elif has_key:
            self.status.content = t.callout(
                f"Ready: {c.model_label}.", t.STATUS_COLOURS["full"], ft.Icons.CHECK_CIRCLE_OUTLINE
            )
        else:
            self.status.content = t.callout(
                "No API key yet. Paste one below, or switch on Demo mode.", t.STATUS_COLOURS["review"], ft.Icons.KEY
            )
        self.root.content = ft.Column(
            [
                t.heading("Settings", "Choose the AI model that reads and marks the scripts."),
                self.status,
                t.card(
                    ft.Column(
                        [
                            self.demo,
                            ft.Divider(height=t.SPACE_S),
                            self.fields,
                        ],
                        spacing=t.SPACE_M,
                    ),
                    padding=t.SPACE_L,
                ),
                ft.Row([t.primary_button("Save settings", ft.Icons.SAVE, self._on_save)]),
                t.muted(f"Your saved work lives in {c.settings.data_dir}"),
            ],
            spacing=t.SPACE_L,
            scroll=ft.ScrollMode.AUTO,
            expand=True,
        )

    def _apply_demo(self, demo: bool) -> None:
        for control in (self.provider, self.model, self.base_url, self.api_key):
            control.disabled = demo
        self.fields.controls = [
            self.provider,
            self.model,
            self.base_url,
            self.api_key,
            ft.Column(
                [
                    ft.Text("Scripts marked at the same time", size=13),
                    ft.Row([ft.Container(self.concurrency, width=320), self.concurrency_text]),
                ],
                spacing=0,
            ),
        ]

    @staticmethod
    def _concurrency_label(n: int) -> str:
        return f"{n} at a time" + (" (slower, gentler on rate limits)" if n == 1 else "")

    # ------------------------------------------------------------------ actions

    def _on_concurrency(self, e: Any = None) -> None:
        self.concurrency_text.value = self._concurrency_label(int(self.concurrency.value or 1))
        self.ctx.update(self.concurrency_text)

    def _on_provider(self, e: Any = None) -> None:
        name = self.provider.value or "nvidia"
        self.model.value = ""
        self.model.hint_text = DEFAULT_MODELS.get(name, "model name")
        self.base_url.value = ""
        self.base_url.hint_text = DEFAULT_BASE_URLS.get(name, "https://…/v1")
        self.api_key.value = ""
        same = name == self.controller.real_provider
        self.api_key.hint_text = (
            "Key is set (leave blank to keep, or enter a new key)"
            if same and self.controller.settings.api_key
            else "Paste your API key for this provider"
        )
        self.ctx.update()

    def _on_demo(self, e: Any = None) -> None:
        try:
            self.controller.set_demo_mode(bool(self.demo.value))
        except Exception as exc:
            self.ctx.fail(exc)
        self.refresh()
        self.ctx.state_changed()
        self.ctx.update()

    def _on_save(self, e: Any = None) -> None:
        try:
            changes: dict[str, Any] = {"max_concurrency": int(self.concurrency.value or 1)}
            if not self.controller.demo_mode:
                selected = self.provider.value or "nvidia"
                switched = selected != self.controller.real_provider
                changes.update(
                    provider=selected,
                    model=self.model.value,
                    base_url=self.base_url.value,
                )
                typed_key = (self.api_key.value or "").strip()
                if typed_key:
                    changes["api_key"] = typed_key
                elif switched:
                    changes["api_key"] = None
            self.controller.update_settings(**changes)
        except Exception as exc:
            self.ctx.fail(exc)
            return
        self.ctx.notify("Settings saved.")
        self.refresh()
        self.ctx.state_changed()
        self.ctx.update()


def build(controller: AppController, page_like: ft.Page | None = None) -> ft.Control:
    return SettingsView(UiContext(controller, page_like)).build()
