"""Hand results from worker threads back to Tk safely.

Tk is not thread-safe. Calling widget methods - or even .after() - from a
worker is undefined behaviour and raises outright when no mainloop is
running. The supported pattern is a queue the worker writes to and the main
thread drains on a timer, which is what this does.
"""
import queue
import threading


class Bridge:
    def __init__(self, widget, interval=40):
        self.widget, self.interval = widget, interval
        self.q = queue.Queue()
        self._tick()

    def run(self, fn, on_done, on_error=None):
        """Run fn() off-thread; deliver its result to on_done on the main thread."""
        def work():
            try:
                self.q.put(("ok", fn(), on_done))
            except Exception as exc:                      # noqa: BLE001
                self.q.put(("err", exc, on_error))
        threading.Thread(target=work, daemon=True).start()

    def _tick(self):
        try:
            while True:
                kind, payload, cb = self.q.get_nowait()
                if cb is not None:
                    cb(payload)
                elif kind == "err":
                    raise payload
        except queue.Empty:
            pass
        self.widget.after(self.interval, self._tick)
