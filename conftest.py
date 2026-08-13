r"""
conftest.py — Adds the project root to sys.path so that all packages
(scoring, writing, speaking, data, evaluation, data_pipeline) are importable
when running pytest from d:\IELTS_AI\.
"""
import sys
from pathlib import Path

# Insert project root at the front of sys.path
ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
