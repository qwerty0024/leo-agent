"""Seed-derived theme engine (Tier-2 T4): colour math and contrast floors."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from leo.config import DisplayConfig, Settings
from leo.tui.theme import TOKENS, theme_for
from leo.tui.theme_seeds import (
    DEFAULT_BACKGROUND,
    LIGHT_DEFAULT_BACKGROUND,
    ThemeSeed,
    contrast_ratio,
    derive_skin,
    ensure_contrast,
    mix,
    normalize_hex,
    relative_luminance,
    seed_from_display,
)


def test_hex_normalization_and_mixing() -> None:
    assert normalize_hex("22D3EE") == "#22d3ee"
    assert normalize_hex("not-a-color", "#000000") == "#000000"
    assert mix("#000000", "#ffffff", 0.5) == "#808080"
    assert mix("#000000", "#ffffff", 2.0) == "#ffffff"  # clamped
    assert relative_luminance("#000000") == 0.0
    assert relative_luminance("#ffffff") == pytest.approx(1.0)
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0, rel=1e-3)


@pytest.mark.parametrize("background", ["#000000", "#ffffff", "#7f7f7f", "#0a0e12"])
def test_contrast_floor_is_enforced(background: str) -> None:
    for floor in (2.0, 3.0, 4.5):
        adjusted = ensure_contrast("#777777", background, floor)
        assert contrast_ratio(adjusted, background) >= floor


def test_light_dark_is_detected_from_the_background() -> None:
    assert ThemeSeed(background="#000000").dark is True
    assert ThemeSeed(background="#ffffff").dark is False
    # Mid-greys are light: black text already wins the contrast crossover.
    for light_grey in ("#aaaaaa", "#bbbbbb", "#7f7f7f"):
        assert ThemeSeed(background=light_grey).dark is False, light_grey
    assert ThemeSeed(background="#333333").dark is True
    assert ThemeSeed(background="#ffffff", mode="dark").dark is True
    assert ThemeSeed(background="#000000", mode="light").dark is False


def test_derived_skin_covers_every_token_with_contrast() -> None:
    for seed in (
        ThemeSeed(primary="#22d3ee", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#ff00aa", background="#ffffff"),
    ):
        skin = derive_skin(seed)
        assert set(skin.styles) == set(TOKENS)
        assert skin.dark is seed.dark

        def hex_of(token: str) -> str:
            return next(
                part for part in skin.styles[token].split() if part.startswith("#")
            )

        assert contrast_ratio(hex_of("text"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("primary"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("muted"), seed.background) >= 3.0
        assert contrast_ratio(hex_of("chip"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("assistant"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("userEcho"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("system"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("error"), seed.background) >= 4.5
        assert contrast_ratio(hex_of("thinking"), seed.background) >= 3.0
        assert contrast_ratio(hex_of("tool"), seed.background) >= 3.0
        assert contrast_ratio(hex_of("statusFg"), hex_of("statusBg")) >= 4.5
        assert contrast_ratio(hex_of("selectionFg"), hex_of("selectionBg")) >= 4.5


def test_derived_skins_keep_roles_distinct_and_user_off_primary_hue() -> None:
    import colorsys

    roles = ("userEcho", "assistant", "thinking", "tool", "system", "error")

    def hex_of(skin_styles: dict[str, str], token: str) -> str:
        return next(
            part for part in skin_styles[token].split() if part.startswith("#")
        )

    def hls(color: str) -> tuple[float, float, float]:
        r, g, b = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
        return colorsys.rgb_to_hls(r, g, b)

    seeds = (
        ThemeSeed(primary="#22d3ee", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#e8c07a", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#b9a8ff", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#ff00aa", background="#000000"),
        ThemeSeed(primary="#22c55e", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#ef4444", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#808080", background=DEFAULT_BACKGROUND),
        ThemeSeed(primary="#22d3ee", background=LIGHT_DEFAULT_BACKGROUND),
        ThemeSeed(primary="#e8c07a", background="#ffffff"),
    )
    for seed in seeds:
        skin = derive_skin(seed)
        colors = {role: hex_of(skin.styles, role) for role in roles}
        assert len(set(colors.values())) == len(roles), (seed, colors)
        for role in ("userEcho", "assistant", "system", "error"):
            assert contrast_ratio(colors[role], seed.background) >= 4.5, (seed, role, colors[role])
        for role in ("thinking", "tool"):
            assert contrast_ratio(colors[role], seed.background) >= 3.0, (seed, role, colors[role])
        primary = hex_of(skin.styles, "primary")
        p_h, _, p_s = hls(primary)
        u_h, _, u_s = hls(colors["userEcho"])
        if p_s >= 0.15 and u_s >= 0.15:
            diff = abs(p_h - u_h) * 360.0
            hue_distance = min(diff, 360.0 - diff)
            assert hue_distance >= 60.0, (seed, primary, colors["userEcho"], hue_distance)


def test_derived_skins_avoid_collisions_on_mid_grey_backgrounds() -> None:
    roles = ("userEcho", "assistant", "thinking", "tool", "system", "error")

    def hex_of(skin_styles: dict[str, str], token: str) -> str:
        return next(
            part for part in skin_styles[token].split() if part.startswith("#")
        )

    repro = ThemeSeed(primary="#2f7c62", background="#757575")
    repro_skin = derive_skin(repro)
    repro_colors = {role: hex_of(repro_skin.styles, role) for role in roles}
    assert len(set(repro_colors.values())) == len(roles), repro_colors
    for role in ("userEcho", "assistant", "system", "error"):
        assert contrast_ratio(repro_colors[role], "#757575") >= 4.5, (role, repro_colors[role])
    for role in ("thinking", "tool"):
        assert contrast_ratio(repro_colors[role], "#757575") >= 3.0, (role, repro_colors[role])

    for background in ("#000000", "#1a1a1a", "#737373", "#757575", "#767676", "#777777", "#7f7f7f", "#d4d4d4", "#ffffff"):
        for primary in ("#2f7c62", "#22d3ee", "#e8c07a", "#b9a8ff", "#ff00aa", "#000000", "#808080", "#ffffff"):
            seed = ThemeSeed(primary=primary, background=background)
            skin = derive_skin(seed)
            colors = {role: hex_of(skin.styles, role) for role in roles}
            assert len(set(colors.values())) == len(roles), (seed, colors)
            for role in ("userEcho", "assistant", "system", "error"):
                assert contrast_ratio(colors[role], background) >= 4.5, (seed, role, colors[role])
            for role in ("thinking", "tool"):
                assert contrast_ratio(colors[role], background) >= 3.0, (seed, role, colors[role])


def test_display_seeds_resolve_and_validate() -> None:
    assert seed_from_display(DisplayConfig()) is None
    seeded = DisplayConfig(seed_primary="#ff0000", seed_background="#ffffff")
    seed = seed_from_display(seeded)
    assert seed is not None and seed.primary == "#ff0000" and seed.dark is False

    settings = Settings(display=seeded)
    assert theme_for(settings).name == "seed"
    assert theme_for(Settings()).name == "leo"
    assert theme_for({"display": {"seed_background": "#000000"}}).name == "seed"

    # Pinning light without a background picks a light canvas, not the
    # near-black default with a contradictory dark=false flag.
    pinned = seed_from_display(
        DisplayConfig(seed_primary="#22d3ee", seed_mode="light")
    )
    assert pinned is not None
    assert pinned.background == LIGHT_DEFAULT_BACKGROUND
    assert pinned.dark is False

    with pytest.raises(ValidationError):
        DisplayConfig(seed_primary="red")
