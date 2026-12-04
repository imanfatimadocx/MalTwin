"""
pytest conftest — ensure project root is on sys.path for all tests.
"""
import sys
import os

# Tests check the documented default thresholds, not ones tuned on a local dataset
os.environ.setdefault('MALTWIN_USE_THRESHOLDS', '0')

sys.path.insert(0, os.path.dirname(__file__))
