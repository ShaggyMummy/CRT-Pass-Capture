"""Hot-folder daemon: watch the inbox, process new videos, write to the outbox."""
from __future__ import annotations

import logging
import shutil
import time
import traceback
from pathlib import Path

from .pipeline import Pipeline

log = logging.getLogger(__name__)


class Watcher:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        p = cfg["paths"]
        self.inbox, self.outbox = Path(p["inbox"]), Path(p["outbox"])
        self.done, self.failed = Path(p["done"]), Path(p["failed"])
        for d in (self.inbox, self.outbox, self.done, self.failed):
            d.mkdir(parents=True, exist_ok=True)
        w = cfg["watch"]
        self.poll = float(w["poll_s"])
        self.stable_checks = int(w["stable_checks"])
        self.exts = {e.lower() for e in w["extensions"]}
        self._sizes: dict[Path, tuple[int, int]] = {}  # path -> (size, unchanged count)
        self.pipeline: Pipeline | None = None

    def _candidates(self) -> list[Path]:
        return sorted(f for f in self.inbox.iterdir()
                      if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in self.exts)

    def _is_stable(self, f: Path) -> bool:
        """True once the size has not changed for ``stable_checks`` polls (copy finished)."""
        size = f.stat().st_size
        prev, count = self._sizes.get(f, (-1, 0))
        count = count + 1 if size == prev else 0
        self._sizes[f] = (size, count)
        return count >= self.stable_checks and size > 0

    def _move(self, f: Path, dest_dir: Path) -> None:
        dest = dest_dir / f.name
        if dest.exists():
            dest = dest_dir / f"{f.stem}_{int(time.time())}{f.suffix}"
        shutil.move(str(f), str(dest))

    def process_ready(self) -> list[Path]:
        outputs = []
        for f in self._candidates():
            if not self._is_stable(f):
                continue
            self._sizes.pop(f, None)
            if self.pipeline is None:
                self.pipeline = Pipeline(self.cfg)
            log.info("processing %s", f.name)
            try:
                res = self.pipeline.process(f)
                self._move(f, self.done)
                outputs.append(Path(res.output))
                log.info("done %s -> %s (%d frames, %d verify failures, %d retries)", f.name,
                         res.output, res.frames, res.stats.verify_failures, res.stats.retries)
            except Exception:
                log.error("failed %s\n%s", f.name, traceback.format_exc())
                (self.failed / f"{f.stem}.error.txt").write_text(traceback.format_exc())
                self._move(f, self.failed)
        return outputs

    def run(self, once: bool = False) -> None:
        log.info("watching %s", self.inbox)
        try:
            while True:
                self.process_ready()
                if once:
                    return
                time.sleep(self.poll)
        except KeyboardInterrupt:
            log.info("stopping")
        finally:
            if self.pipeline:
                self.pipeline.close()
