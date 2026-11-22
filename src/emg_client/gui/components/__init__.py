"""Reusable GUI component library (DEC-004: collapsible cards, metric pills, sliders, rows)."""

from __future__ import annotations

LIGHT_THEME_QSS = """
QMainWindow, QWidget {
    background-color: #F8FAFC;
    color: #0F172A;
    font-size: 13px;
}
"""

DARK_THEME_QSS = """
QMainWindow, QWidget {
    background-color: #0F172A;
    color: #F8FAFC;
    font-size: 13px;
}
"""

__all__ = ["DARK_THEME_QSS", "LIGHT_THEME_QSS"]
