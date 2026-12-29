"""Shared Midnight Navy Dark Theme design system for Si-Ware NIR Chemometrics pipeline reports.
"""

from __future__ import annotations

import base64
from pathlib import Path
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

PLOTLY_JS = '<script type="text/javascript">\n' + get_plotlyjs().replace("</script>", r"<\/script>") + "\n</script>"

COLORWAY = ["#70C5D7", "#38BDF8", "#10B981", "#F59E0B", "#F43F5E", "#A78BFA", "#94A3B8"]


def load_siware_logo_b64() -> str:
    """Base64-encode assets/siware_logo.png cleanly for 100% offline rendering."""
    logo_path = Path("assets/siware_logo.png")
    if logo_path.exists():
        b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        return f'<img class="logo-img" src="data:image/png;base64,{b64}" alt="Si-ware Systems logo" height="40">'
    return """
<svg class="logo-svg" viewBox="0 0 120 44" xmlns="http://www.w3.org/2000/svg">
  <rect width="120" height="44" fill="#071022" rx="8"/>
  <circle cx="24" cy="22" r="10" fill="#70C5D7"/>
  <circle cx="60" cy="22" r="8" fill="#10B981"/>
  <text x="96" y="28" font-family="system-ui,Segoe UI,sans-serif" font-size="11" font-weight="700" fill="#F1F5F9">siware</text>
</svg>
"""


DARK_THEME_CSS = """
<style>
:root {
    --bg-canvas: radial-gradient(circle at 18% 0%, #102652 0%, #071022 50%, #040914 100%);
    --bg-card: rgba(13, 25, 51, 0.84);
    --bg-card-hover: rgba(22, 38, 74, 0.9);
    --border-glass: rgba(112, 197, 215, 0.18);
    --border-glass-glow: rgba(112, 197, 215, 0.45);
    --text-main: #F1F5F9;
    --text-muted: #94A3B8;
    --accent-cyan: #70C5D7;
    --accent-sky: #38BDF8;
    --accent-emerald: #10B981;
    --accent-amber: #F59E0B;
    --accent-rose: #F43F5E;
    --accent-purple: #A78BFA;
    --siware-navy: #071022;
}

* { box-sizing: border-box; }
body {
    font-family: system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg-canvas);
    color: var(--text-main);
    line-height: 1.6;
    margin: 0;
    padding: 0;
    min-height: 100vh;
}
body::before {
    content: "";
    position: fixed;
    top: 0; left: 0; width: 100%; height: 100%;
    background-image: linear-gradient(rgba(112,197,215,0.035) 1px, transparent 1px),
                      linear-gradient(90deg, rgba(112,197,215,0.035) 1px, transparent 1px);
    background-size: 32px 32px;
    pointer-events: none;
    z-index: 0;
}
.container { max-width: 1280px; margin: 0 auto; padding: 28px 24px; position: relative; z-index: 1; }

/* Sticky Top Header with Progress Bar & Logo Pill */
.header-bar {
    background: rgba(7, 16, 34, 0.88);
    backdrop-filter: blur(14px);
    border-bottom: 1px solid rgba(112, 197, 215, 0.22);
    padding: 14px 28px;
    display: flex;
    align-items: center;
    gap: 22px;
    margin: -28px -24px 32px -24px;
    position: sticky;
    top: 0;
    z-index: 1000;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.6), 0 0 20px rgba(112, 197, 215, 0.12);
}
.header-bar::after {
    content: "";
    position: absolute;
    bottom: 0; left: 0; width: 100%; height: 3px;
    background: linear-gradient(90deg, #70C5D7, #0068A8);
}
.logo-pill {
    background: rgba(255, 255, 255, 0.96);
    padding: 6px 14px;
    border-radius: 10px;
    box-shadow: 0 0 20px rgba(112, 197, 215, 0.28);
    display: flex;
    align-items: center;
}
.logo-img { height: 38px; width: auto; display: block; }
.header-text { flex: 1 1 auto; min-width: 0; }
.header-title { font-size: 1.2rem; font-weight: 700; margin: 0 0 2px; color: #F8FAFC; letter-spacing: -0.01em; }
.header-sub { font-size: 0.83rem; color: var(--text-muted); margin: 0; }

/* Smooth Scroll Nav Pills */
.nav-pills {
    display: flex;
    gap: 10px;
    overflow-x: auto;
    padding-bottom: 6px;
    margin-bottom: 30px;
    border-bottom: 1px solid var(--border-glass);
    scrollbar-width: thin;
}
.nav-pill {
    flex: 0 0 auto;
    background: rgba(13, 25, 51, 0.7);
    border: 1px solid var(--border-glass);
    border-radius: 999px;
    padding: 8px 18px;
    font-size: 0.83rem;
    font-weight: 600;
    color: var(--text-muted);
    cursor: pointer;
    text-decoration: none;
    white-space: nowrap;
    transition: all 0.2s ease;
}
.nav-pill:hover { color: var(--accent-cyan); border-color: var(--border-glass-glow); background: rgba(112, 197, 215, 0.1); }
.nav-pill.active { background: var(--accent-cyan); color: var(--siware-navy); border-color: var(--accent-cyan); box-shadow: 0 0 15px rgba(112, 197, 215, 0.4); }

.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 44px 0 18px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--border-glass);
}
.section-header h2 { margin: 0; font-size: 1.35rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.01em; }
.ar-title { font-size: 1.15rem; color: var(--accent-cyan); font-family: 'Amiri', 'Traditional Arabic', sans-serif; direction: rtl; }

.card {
    background: var(--bg-card);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 24px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45);
    transition: border-color 0.2s;
}
.card:hover { border-color: rgba(112, 197, 215, 0.35); }
.card-title { font-weight: 700; font-size: 1.05rem; color: #F8FAFC; margin: 0 0 14px; display: flex; align-items: center; gap: 10px; }
.card-body { font-size: 0.93rem; color: var(--text-muted); }
.card-body strong { color: #F8FAFC; }

/* Responsive KPI Grid (No Overflow) */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 16px;
    margin: 16px 0 24px;
}
.kpi-card {
    background: var(--bg-card);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border-glass);
    border-radius: 14px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; width: 4px; height: 100%;
    background: linear-gradient(180deg, var(--accent-cyan), var(--accent-emerald));
}
.kpi-value { font-size: 1.7rem; font-weight: 800; color: var(--accent-cyan); line-height: 1.15; font-variant-numeric: tabular-nums; }
.kpi-label { font-size: 0.78rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-top: 6px; font-weight: 700; }
.kpi-sub { font-size: 0.82rem; color: var(--text-muted); margin-top: 6px; display: flex; align-items: center; gap: 8px; font-variant-numeric: tabular-nums; }
.delta-pill { display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; }
.delta-pill.good { background: rgba(16, 185, 129, 0.2); color: var(--accent-emerald); border: 1px solid rgba(16,185,129,0.3); }
.delta-pill.warn { background: rgba(245, 158, 11, 0.2); color: var(--accent-amber); border: 1px solid rgba(245,158,11,0.3); }

.chart-wrap {
    background: rgba(6, 14, 30, 0.72);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 24px;
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.45);
}
.grid-2 { display: grid; gap: 20px; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); margin-bottom: 24px; }
.small-note { font-size: 0.85rem; color: var(--text-muted); margin-top: 8px; }

/* Tables */
table { width: 100%; border-collapse: collapse; font-size: 0.87rem; margin: 14px 0 22px; color: var(--text-main); font-variant-numeric: tabular-nums; }
th, td { border: 1px solid rgba(112, 197, 215, 0.12); padding: 11px 15px; text-align: left; }
th { background: rgba(15, 31, 61, 0.9); color: #F8FAFC; font-weight: 700; font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }
tr:nth-child(even) td { background: rgba(255, 255, 255, 0.015); }
tr:hover td { background: rgba(112, 197, 215, 0.05); }

.badge-ok { color: var(--accent-emerald); font-weight: 700; }
.badge-bad { color: var(--accent-rose); font-weight: 700; }
.badge-warn { color: var(--accent-amber); font-weight: 700; }

/* Interactive Tabs & Controls */
.tabs { display: flex; gap: 8px; margin-bottom: 18px; overflow-x: auto; border-bottom: 1px solid var(--border-glass); padding-bottom: 8px; }
.tab-btn {
    background: rgba(13, 25, 51, 0.5); border: 1px solid var(--border-glass);
    border-radius: 10px 10px 0 0; padding: 10px 20px; font-size: 0.85rem; cursor: pointer; color: var(--text-muted);
    transition: all 0.15s; font-weight: 600;
}
.tab-btn:hover { color: #F8FAFC; background: rgba(22, 38, 74, 0.8); }
.tab-btn.active { background: rgba(13, 25, 51, 0.95); color: var(--accent-cyan); border-color: var(--border-glass-glow); border-bottom-color: rgba(13, 25, 51, 0.95); font-weight: 700; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }

.toggle-group { display: flex; gap: 10px; flex-wrap: wrap; margin: 14px 0; }
.toggle-pill {
    background: rgba(13, 25, 51, 0.7); border: 1px solid var(--border-glass);
    border-radius: 999px; padding: 7px 18px; font-size: 0.82rem; font-weight: 600; color: var(--text-muted);
    cursor: pointer; transition: all 0.15s;
}
.toggle-pill:hover { color: #F8FAFC; border-color: rgba(112,197,215,0.3); }
.toggle-pill.active { background: var(--accent-cyan); color: var(--siware-navy); border-color: var(--accent-cyan); box-shadow: 0 0 12px rgba(112,197,215,0.4); }
</style>
"""


def apply_dark_plotly_layout(fig: go.Figure, title: str, height: int = 420) -> go.Figure:
    """Apply standard Midnight Navy dark theme layout to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, x=0.03, xanchor="left", font=dict(color="#F8FAFC", size=15, family="system-ui, sans-serif")),
        height=height,
        margin=dict(t=85, b=60, l=65, r=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6, 14, 30, 0.72)",
        font=dict(family="system-ui, -apple-system, 'Segoe UI', sans-serif", color="#E2E8F0", size=12),
        colorway=COLORWAY,
        hoverlabel=dict(bgcolor="#0D1D3A", bordercolor="#70C5D7", font=dict(color="#F8FAFC", size=12)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="right",
            x=1,
            bgcolor="rgba(13, 25, 51, 0.9)",
            bordercolor="rgba(112, 197, 215, 0.2)",
            borderwidth=1,
            font=dict(color="#CBD5E1", size=11),
        ),
        xaxis=dict(
            gridcolor="rgba(112, 197, 215, 0.12)",
            zerolinecolor="rgba(112, 197, 215, 0.35)",
            color="#94A3B8",
            showgrid=True,
            zeroline=True,
        ),
        yaxis=dict(
            gridcolor="rgba(112, 197, 215, 0.12)",
            zerolinecolor="rgba(112, 197, 215, 0.35)",
            color="#94A3B8",
            showgrid=True,
            zeroline=True,
        ),
    )
    return fig


def fig_to_div(fig: go.Figure) -> str:
    """Render a Plotly figure to an offline HTML <div>."""
    import plotly.io as pio
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=False,
        config={"responsive": True, "displaylogo": False},
    )
