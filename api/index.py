"""Vercel serverless entry point: reuses the stdlib Handler unchanged."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.app import Handler as handler  # noqa: E402,F401
