"""
Generate a Jupyter-style HTML notebook report from the analysis
Run this to produce notebooks/analysis_report.html
"""
import subprocess
import sys
import os

# Run analysis first
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open("analysis.py").read())
