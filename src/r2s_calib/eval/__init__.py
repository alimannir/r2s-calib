"""Benchmark evaluation and headless visualization utilities."""

from r2s_calib.eval.benchmark import (
    BenchmarkReport,
    ConditionMetrics,
    run_benchmark,
    split_episodes,
)
from r2s_calib.eval.render_video import render_benchmark_plot, render_side_by_side_video

__all__ = [
    "BenchmarkReport",
    "ConditionMetrics",
    "render_benchmark_plot",
    "render_side_by_side_video",
    "run_benchmark",
    "split_episodes",
]
