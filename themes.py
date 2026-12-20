"""Colour themes. Each theme becomes a block of CSS variables consumed by styles.css and charts.py."""
import config

THEMES = {
    "Amber Defense": dict(
        mode="dark", bg="#0D0B07", panel="#14110C", panel_rgb="20,17,12",
        text="#FAFAFA", soft="#e7e5e4", muted="#a8a29e", spine="#3d3119",
        accent="#F59E0B", accent_rgb="245,158,11", accent2="#FBBF24", accent_dark="#D97706",
        glow_rgb="217,119,6", glow_a="0.20", glow_b="0.12", on_accent="#0D0B07",
        spam_text="#FBBF24", spam_bar="#F59E0B", spam_rgb="245,158,11",
        safe_text="#4ade80", safe_bar="#4ADE80", safe_rgb="34,197,94",
        mesh_color="#F59E0B", mesh_opacity="0.22",
    ),
    "Ocean Blue": dict(
        mode="dark", bg="#060B12", panel="#0C1520", panel_rgb="12,21,32",
        text="#F1F5F9", soft="#cbd5e1", muted="#94a3b8", spine="#1e3a52",
        accent="#38BDF8", accent_rgb="56,189,248", accent2="#7DD3FC", accent_dark="#0284C7",
        glow_rgb="2,132,199", glow_a="0.20", glow_b="0.14", on_accent="#04121C",
        spam_text="#FDA4AF", spam_bar="#FB7185", spam_rgb="251,113,133",
        safe_text="#4ade80", safe_bar="#4ADE80", safe_rgb="34,197,94",
        mesh_color="#38BDF8", mesh_opacity="0.20",
    ),
    "Daylight": dict(
        mode="light", bg="#FAF7F2", panel="#FFFFFF", panel_rgb="255,255,255",
        text="#1c1917", soft="#44403c", muted="#57534e", spine="#d6cfc4",
        accent="#D97706", accent_rgb="217,119,6", accent2="#F59E0B", accent_dark="#B45309",
        glow_rgb="245,158,11", glow_a="0.14", glow_b="0.10", on_accent="#FFFFFF",
        spam_text="#B45309", spam_bar="#D97706", spam_rgb="217,119,6",
        safe_text="#15803D", safe_bar="#16A34A", safe_rgb="22,163,74",
        mesh_color="#D97706", mesh_opacity="0.16",
    ),
}

_EDGES = [(80, 60, 210, 140), (210, 140, 360, 80), (360, 80, 520, 170), (210, 140, 170, 290),
          (170, 290, 340, 260), (340, 260, 360, 80), (340, 260, 520, 170), (340, 260, 470, 390),
          (170, 290, 70, 430), (70, 430, 260, 470), (260, 470, 340, 260), (260, 470, 470, 390),
          (470, 390, 560, 520), (260, 470, 360, 570)]
_NODES = [(80, 60, 3), (210, 140, 4.5), (360, 80, 3.5), (520, 170, 4), (170, 290, 3), (340, 260, 5),
          (470, 390, 3.5), (70, 430, 3), (260, 470, 4), (560, 520, 3), (360, 570, 3)]


def mesh_uri(color: str, opacity: str) -> str:
    """Inline SVG 'neural network' background, tinted with the theme's accent colour."""
    c = color.replace("#", "%23")
    lines = "".join(f"%3Cline x1='{a}' y1='{b}' x2='{x}' y2='{y}'/%3E" for a, b, x, y in _EDGES)
    dots = "".join(f"%3Ccircle cx='{x}' cy='{y}' r='{r}'/%3E" for x, y, r in _NODES)
    return (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='600' height='600' "
        "viewBox='0 0 600 600'%3E"
        f"%3Cg stroke='{c}' stroke-opacity='{opacity}' stroke-width='1'%3E{lines}%3C/g%3E"
        f"%3Cg fill='{c}' fill-opacity='0.55'%3E{dots}%3C/g%3E%3C/svg%3E"
    )


def build_css(name: str) -> str:
    """:root variables for the chosen theme + the shared stylesheet, wrapped in <style>."""
    t = THEMES[name]
    variables = {
        "bg": t["bg"], "panel": t["panel"], "panel-rgb": t["panel_rgb"], "text": t["text"],
        "soft": t["soft"], "muted": t["muted"], "spine": t["spine"], "accent": t["accent"],
        "accent-rgb": t["accent_rgb"], "accent-2": t["accent2"], "accent-dark": t["accent_dark"],
        "glow-rgb": t["glow_rgb"], "glow-a": t["glow_a"], "glow-b": t["glow_b"],
        "on-accent": t["on_accent"], "spam-text": t["spam_text"], "spam-bar": t["spam_bar"],
        "spam-rgb": t["spam_rgb"], "safe-text": t["safe_text"], "safe-bar": t["safe_bar"],
        "safe-rgb": t["safe_rgb"],
        "mesh": f'url("{mesh_uri(t["mesh_color"], t["mesh_opacity"])}")',
    }
    root = ":root{" + ";".join(f"--{k}:{v}" for k, v in variables.items()) + "}"
    return f"<style>{root}\n{config.CSS_PATH.read_text(encoding='utf-8')}</style>"
