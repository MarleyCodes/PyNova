"""Lightweight REINFORCE gradient progress reporting without extra dependencies.

Progress is emitted on stderr. When piped through '2>&1 | tee', every update
becomes a newline for an auditable log; on a TTY, one live line is refreshed.
It reports completed trajectories, not the final adapter-save phase.
"""
import sys
import time


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class GradientProgress:
    def __init__(self, total, *, stream=None, clock=None, bar_width=20):
        if type(total) is not int or total <= 0:
            raise ValueError("Gradient progress requires a positive trajectory count")
        if type(bar_width) is not int or not 4 <= bar_width <= 100:
            raise ValueError("bar_width must be 4-100")
        self.total = total
        self.stream = sys.stderr if stream is None else stream
        self.clock = time.monotonic if clock is None else clock
        self.bar_width = bar_width
        self.started = self.clock()
        self.completed = 0
        self.terminal = bool(getattr(self.stream, "isatty", lambda: False)())
        self._emit("Starting REINFORCE gradient accumulation "
                   f"(0/{self.total} trajectories)")

    def _emit(self, text, *, finished=False):
        # Text logs stay readable and auditable under tee / redirection.
        suffix = "\n" if not self.terminal or finished else "\r"
        self.stream.write(text + suffix)
        self.stream.flush()

    def advance(self, *, task_id):
        if self.completed >= self.total:
            raise ValueError("Progress advanced beyond expected trajectories")
        self.completed += 1
        elapsed = max(0.0, self.clock() - self.started)
        eta = elapsed / self.completed * (self.total - self.completed)
        filled = self.bar_width * self.completed // self.total
        bar = "#" * filled + "-" * (self.bar_width - filled)
        pct = self.completed / self.total * 100.0
        self._emit(
            f"RL gradients [{bar}] {self.completed}/{self.total} "
            f"({pct:.1f}%) elapsed={format_duration(elapsed)} "
            f"ETA={format_duration(eta)} task={task_id}",
            finished=self.completed == self.total,
        )

    def phase(self, description):
        self._emit(f"RL update: {description}", finished=True)
