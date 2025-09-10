from __future__ import annotations

import gradio as gr


def make_theme() -> gr.themes.ThemeClass:
    # Keep args compatible across Gradio versions
    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="cyan",
        neutral_hue="slate",
    )
    try:
        theme = theme.set(
            body_background_fill="*surface",
            block_background_fill="*background_fill_primary",
            button_primary_background_fill="*primary_500",
            button_primary_background_fill_hover="*primary_400",
            button_primary_text_color="white",
            input_background_fill="*background_fill_secondary",
        )
    except Exception:
        # Older Gradio may not support all tokens; ignore customization
        pass
    return theme
