"""Transport protocol boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Protocol


class DeviceTransport(Protocol):
    def deploy(self, files: Iterable[Path], remote_dir: str) -> None:
        """Copy experiment artifacts to the device."""

    def run(self, command: Mapping[str, object]) -> Iterable[Mapping[str, object]]:
        """Run an experiment and stream structured events."""

