from pathlib import Path
import sys

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from streamshield import server

backend_routes = [
    route for route in server.routes if getattr(route, "path", None) not in {"/", "/static"}
]

app = st.App(
    str(ROOT_DIR / "streamlit_app.py"),
    routes=backend_routes,
    lifespan=server.lifespan,
)
