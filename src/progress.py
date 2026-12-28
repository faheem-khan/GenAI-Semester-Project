"""A small progress bar with a running clock, so a long step never looks frozen. Uses only what Python brings along."""
import sys
import threading
import time


class Bar:
    """with Bar("Training", 100) as bar: bar.to(40)     The clock keeps running between two calls of to()."""

    def __init__(self, label, total, width=20):
        self.label, self.total, self.width, self.done, self.note = label, max(1, total), width, 0, ""
        self.live = sys.stdout.isatty()                # in a file or a pipe only the finished bar is written
        self.t0, self.stop = time.time(), threading.Event()

    def __enter__(self):
        if self.live:
            self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        if self.live:
            self.thread.join()
        self._draw(); print(flush=True)

    def to(self, done, note=None):
        self.done = min(done, self.total); self.note = self.note if note is None else note

    def step(self):
        self.to(self.done + 1)

    def _run(self):
        while not self.stop.wait(0.5):
            self._draw()

    def _draw(self):
        part = self.done / self.total; full = int(self.width * part); s = int(time.time() - self.t0)
        text = f"  {self.label:<25} [{'#' * full}{'.' * (self.width - full)}] {100 * part:3.0f} %  {s // 60}:{s % 60:02d}  {self.note:<12}"
        print(("\r" if self.live else "") + text[:78].rstrip().ljust(78 if self.live else 0), end="", flush=True)
