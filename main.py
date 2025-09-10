import os
import sys

# Ensure local package imports work whether run as `python main.py` inside
# `recent/` or as `python recent/main.py` from parent directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.gui import launch_app


if __name__ == "__main__":
    launch_app()
