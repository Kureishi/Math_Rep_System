"""Run the web app from a clone without installing it:  streamlit run app.py

The app itself is math_rep/app.py. This file only puts the project folder on the import path and runs it again on every Streamlit rerun, and it is
not part of the installed package (`pip install math-rep` gives you the `math-rep` command instead; `pip install -e .` gives you both).
"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
runpy.run_module("math_rep.app", run_name="__main__")
