"""Reference inference protocol boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Protocol

from kbench.config import ExperimentConfig


class ReferenceRunner(Protocol):
    def run(
        self,
        config: ExperimentConfig,
        samples: Iterable[Path],
    ) -> Iterable[Mapping[str, object]]:
        """Yield reference predictions for accuracy comparison."""

