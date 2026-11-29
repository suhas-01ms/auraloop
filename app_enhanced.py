"""
Zero-Edit Runtime Wrapper for AuraLoop.
Run with: streamlit run app_enhanced.py
"""

from __future__ import annotations

import functools
import inspect
import runpy
from pathlib import Path

import streamlit as st

from baseline_guard import EmpiricalBayesBaselineGuard

APP_PATH = Path(__file__).resolve().parent / "app.py"


def _get_guard() -> EmpiricalBayesBaselineGuard:
    if "_eb_baseline_guard" not in st.session_state:
        st.session_state["_eb_baseline_guard"] = EmpiricalBayesBaselineGuard()
    return st.session_state["_eb_baseline_guard"]


def _patch_plotly_chart() -> None:
    if getattr(st.plotly_chart, "_auraloop_patched", False):
        return

    original_plotly_chart = st.plotly_chart

    @functools.wraps(original_plotly_chart)
    def wrapped_plotly_chart(figure_or_data, *args, **kwargs):
        try:
            traces = getattr(figure_or_data, "data", None)
            if traces:
                for trace in traces:
                    line = getattr(trace, "line", None)
                    if line is not None and getattr(line, "shape", None) == "spline":
                        line.shape = "linear"
        except Exception:
            pass
        return original_plotly_chart(figure_or_data, *args, **kwargs)

    wrapped_plotly_chart._auraloop_patched = True
    st.plotly_chart = wrapped_plotly_chart


def _patch_extractor_module() -> None:
    try:
        import extractor
    except Exception:
        return

    if getattr(extractor, "_auraloop_guard_patched", False):
        return

    def _wrap_callable(fn):
        @functools.wraps(fn)
        def _inner(*args, **kwargs):
            result = fn(*args, **kwargs)
            if result is not None and (
                isinstance(result, dict)
                or any(hasattr(result, k) for k in ("current_hr", "current_heart_rate", "hr_bpm", "hr"))
            ):
                return _get_guard().apply_to_metrics(result)
            return result

        return _inner

    for name, obj in inspect.getmembers(extractor, inspect.isfunction):
        if any(tok in name.lower() for tok in ("extract", "compute", "feature", "metric", "snapshot")):
            setattr(extractor, name, _wrap_callable(obj))

    for _, cls in inspect.getmembers(extractor, inspect.isclass):
        if cls.__module__ != extractor.__name__:
            continue
        for m_name, m_obj in inspect.getmembers(cls, inspect.isfunction):
            if any(tok in m_name.lower() for tok in ("extract", "compute", "feature", "metric", "snapshot")):
                setattr(cls, m_name, _wrap_callable(m_obj))

    extractor._auraloop_guard_patched = True


_patch_plotly_chart()
_patch_extractor_module()

runpy.run_path(str(APP_PATH), run_name="__main__")

guard = _get_guard()
status_label = (
    f"LOCKED ({guard._locked_baseline:.1f} BPM)"
    if guard._locked_baseline is not None
    else f"CALIBRATING ({guard._baseline_quality:.0f}%)"
)

col_info, col_btn = st.columns([4, 1])
with col_info:
    st.caption(
        f"Baseline Anchor Mode: Empirical-Bayes (Indian Clinical Prior 72.0 BPM) | Status: {status_label}"
    )
with col_btn:
    if st.button("Recalibrate Baseline", key="eb_recalibrate_btn", width="stretch"):
        guard.reset()
        st.rerun()
