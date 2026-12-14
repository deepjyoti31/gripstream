"""Rule-based per-episode quality checks and the `quality.json` sidecar.

Typical use::

    from gripstream.quality import QualityConfig, check_dataset, build_report, write_report

    cfg = QualityConfig.for_profile("standard")
    results = check_dataset("packed/", cfg)
    write_report(build_report(results, cfg, "pusht"), "packed/")
"""

from __future__ import annotations

from gripstream.quality.checks import CHECKS, EpisodeResult, Flag, check_episode, check_signals
from gripstream.quality.config import PROFILES, QualityConfig
from gripstream.quality.report import (
    REPORT_FILE,
    QualityCollector,
    build_report,
    check_dataset,
    is_packed,
    load_report,
    write_report,
)

__all__ = [
    "CHECKS",
    "PROFILES",
    "REPORT_FILE",
    "EpisodeResult",
    "Flag",
    "QualityCollector",
    "QualityConfig",
    "build_report",
    "check_dataset",
    "check_episode",
    "check_signals",
    "is_packed",
    "load_report",
    "write_report",
]
