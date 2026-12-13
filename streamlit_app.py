from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"

st.set_page_config(
    page_title="StreamShield AI — Real-Time Moderator",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def load_interface() -> tuple[str, str, str]:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    javascript = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    _, body_marker, remainder = html.partition("<body>")
    body, end_marker, _ = remainder.partition("</body>")
    if not body_marker or not end_marker:
        raise RuntimeError("Could not find the HTML body in static/index.html")

    streamlit_overrides = """
.stApp { background: var(--bg); }
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
footer { display: none; }
[data-testid="stMainBlockContainer"] {
  max-width: 100%;
  padding: 0;
}
"""
    return body, css + streamlit_overrides, javascript


html, css, javascript = load_interface()
st.html(f"<style>{css}</style>")
interface = st.components.v2.component(
    "streamshield_interface",
    html=html,
    js=f"export default function(component) {{\n{javascript}\n}}",
    isolate_styles=False,
)
interface(key="streamshield-interface")
