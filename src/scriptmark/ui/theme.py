"""Look and feel: one seed colour, Material 3, and small reusable building blocks for the views."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import flet as ft

from scriptmark.ui.controller import ConfidenceLevel, QuestionStatus, confidence_level

APP_TITLE = "ScriptMark — AI-assisted marking"
SEED = "#00696B"  # deep teal
FONT_FAMILY = None  # platform default (Roboto / Segoe UI / SF): familiar for teachers

SPACE_XS = 4
SPACE_S = 8
SPACE_M = 16
SPACE_L = 24
SPACE_XL = 32
RADIUS = 12

# Same meaning as the overlay drawn on the page photos (imaging.overlay.COLOURS).
STATUS_COLOURS: dict[str, str] = {
    "full": "#2E7D32",  # green
    "partial": "#F59E0B",  # amber
    "zero": "#C62828",  # red
    "review": "#8E3C8C",  # purple
}
STATUS_LABELS: dict[str, str] = {
    "full": "Full marks",
    "partial": "Part marks",
    "zero": "No marks",
    "review": "Needs review",
}
STATUS_ICONS: dict[str, ft.IconData] = {
    "full": ft.Icons.CHECK_CIRCLE,
    "partial": ft.Icons.TONALITY,
    "zero": ft.Icons.CANCEL,
    "review": ft.Icons.FLAG,
}
CONFIDENCE_COLOURS: dict[str, str] = {"high": "#2E7D32", "medium": "#B26A00", "low": "#C62828"}
CONFIDENCE_LABELS: dict[str, str] = {"high": "High", "medium": "Medium", "low": "Low"}

SCHEME_LABELS: dict[str, str] = {
    "exact": "Exact answer",
    "numeric": "Number",
    "choice": "Multiple choice",
    "keywords": "Key points",
    "rubric": "Rubric (AI-marked)",
}

Handler = Callable[..., Any]


def build_theme(dark: bool = False) -> ft.Theme:
    del dark  # the seed colour drives both brightness variants
    return ft.Theme(
        color_scheme_seed=SEED,
        use_material3=True,
        font_family=FONT_FAMILY,
        visual_density=ft.VisualDensity.COMFORTABLE,
    )


def tint(colour: str, opacity: float = 0.12) -> str:
    return ft.Colors.with_opacity(opacity, colour)


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def heading(text: str, subtitle: str | None = None) -> ft.Control:
    controls: list[ft.Control] = [
        ft.Text(text, theme_style=ft.TextThemeStyle.HEADLINE_SMALL, weight=ft.FontWeight.W_600)
    ]
    if subtitle:
        controls.append(ft.Text(subtitle, color=ft.Colors.ON_SURFACE_VARIANT, size=14))
    return ft.Column(controls, spacing=SPACE_XS)


def muted(text: str, size: float = 13, **kwargs: Any) -> ft.Text:
    return ft.Text(text, color=ft.Colors.ON_SURFACE_VARIANT, size=size, **kwargs)


def pill(text: str, colour: str, *, icon: ft.IconData | None = None, tooltip: str | None = None) -> ft.Control:
    """A small rounded label tinted with ``colour`` (works in light and dark themes)."""
    items: list[ft.Control] = []
    if icon is not None:
        items.append(ft.Icon(icon, size=14, color=colour))
    items.append(ft.Text(text, size=12, weight=ft.FontWeight.W_600, color=colour))
    return ft.Container(
        content=ft.Row(items, spacing=SPACE_XS, tight=True),
        bgcolor=tint(colour, 0.14),
        border=ft.Border.all(1, tint(colour, 0.45)),
        border_radius=999,
        padding=ft.Padding.symmetric(horizontal=10, vertical=3),
        tooltip=tooltip,
    )


def status_pill(status: QuestionStatus) -> ft.Control:
    return pill(STATUS_LABELS[status], STATUS_COLOURS[status], icon=STATUS_ICONS[status])


def confidence_pill(confidence: float, what: str = "Confidence") -> ft.Control:
    level: ConfidenceLevel = confidence_level(confidence)
    return pill(
        f"{what} {confidence:.0%}",
        CONFIDENCE_COLOURS[level],
        tooltip=f"{CONFIDENCE_LABELS[level]} confidence (green ≥ 85%, amber 70–85%, red < 70%)",
    )


def card(content: ft.Control, *, padding: int = SPACE_M, border_colour: str | None = None) -> ft.Container:
    """A calm outlined surface."""
    return ft.Container(
        content=content,
        padding=padding,
        border_radius=RADIUS,
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        border=ft.Border.all(2 if border_colour else 1, border_colour or ft.Colors.OUTLINE_VARIANT),
    )


def empty_state(icon: ft.IconData, title: str, hint: str, action: ft.Control | None = None) -> ft.Control:
    """Centred icon, one line of title, one line of hint and an optional call to action."""
    controls: list[ft.Control] = [
        ft.Container(
            content=ft.Icon(icon, size=40, color=ft.Colors.PRIMARY),
            bgcolor=ft.Colors.PRIMARY_CONTAINER,
            border_radius=999,
            padding=SPACE_L,
        ),
        ft.Text(title, theme_style=ft.TextThemeStyle.TITLE_LARGE, text_align=ft.TextAlign.CENTER),
        muted(hint, size=14, text_align=ft.TextAlign.CENTER),
    ]
    if action is not None:
        controls.append(ft.Container(content=action, padding=ft.Padding.only(top=SPACE_S)))
    return ft.Container(
        content=ft.Column(
            controls,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=SPACE_M,
            tight=True,
        ),
        alignment=ft.Alignment.CENTER,
        expand=True,
        padding=SPACE_XL,
    )


def stat_tile(label: str, value: str, *, icon: ft.IconData, colour: str | None = None) -> ft.Control:
    return ft.Container(
        content=ft.Row(
            [
                ft.Container(
                    content=ft.Icon(icon, color=colour or ft.Colors.PRIMARY, size=22),
                    bgcolor=tint(colour, 0.14) if colour else ft.Colors.PRIMARY_CONTAINER,
                    border_radius=10,
                    padding=10,
                ),
                ft.Column(
                    [
                        ft.Text(value, size=22, weight=ft.FontWeight.W_700),
                        muted(label, size=12),
                    ],
                    spacing=0,
                    tight=True,
                ),
            ],
            spacing=SPACE_M,
            tight=True,
        ),
        padding=SPACE_M,
        border_radius=RADIUS,
        bgcolor=ft.Colors.SURFACE_CONTAINER_LOW,
        border=ft.Border.all(1, ft.Colors.OUTLINE_VARIANT),
        width=200,
    )


def primary_button(
    text: str, icon: ft.IconData | None = None, on_click: Handler | None = None, **kwargs: Any
) -> ft.FilledButton:
    return ft.FilledButton(content=text, icon=icon, on_click=on_click, **kwargs)


def secondary_button(
    text: str, icon: ft.IconData | None = None, on_click: Handler | None = None, **kwargs: Any
) -> ft.OutlinedButton:
    return ft.OutlinedButton(content=text, icon=icon, on_click=on_click, **kwargs)


def callout(text: str, colour: str, icon: ft.IconData = ft.Icons.INFO_OUTLINE) -> ft.Control:
    return ft.Container(
        content=ft.Row(
            [ft.Icon(icon, color=colour, size=18), ft.Text(text, size=13, expand=True, selectable=True)],
            spacing=SPACE_S,
            vertical_alignment=ft.CrossAxisAlignment.START,
        ),
        bgcolor=tint(colour, 0.10),
        border_radius=8,
        padding=ft.Padding.symmetric(horizontal=12, vertical=8),
    )
