"""Interfaces shared by model conversion backends."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from kbench.config import ExperimentConfig


@dataclass(frozen=True)
class ConversionArtifact:
    model_path: Path
    log_path: Path
    compiler_version: str
    manifest_path: Path | None = None
    calibration_manifest_path: Path | None = None


class Converter(Protocol):
    def convert(self, config: ExperimentConfig, output_dir: Path) -> ConversionArtifact:
        """Convert a source model into a target-specific artifact."""
