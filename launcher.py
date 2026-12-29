import os
import sys
from pathlib import Path

os.environ["STREAMLIT_GLOBAL_DEVELOPMENTMODE"] = "false"
os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

if getattr(sys, "frozen", False):
    ROOT = Path(sys._MEIPASS)
else:
    ROOT = Path(__file__).resolve().parent

os.chdir(ROOT)

sys.argv = [
    "streamlit",
    "run",
    str(ROOT / "app.py"),
    "--server.address=localhost",
    "--server.port=8501",
    "--server.headless=true",
    "--global.developmentMode=false"
]

from streamlit.web import cli
cli.main()
