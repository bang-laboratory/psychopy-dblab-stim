import time

import evdev
from psychopy import clock


class WacomPen:  # TODO: subclass from and live up to API of psychopy.event.mouse
    """frame-drained pen input: drain() once per frame, kernel-timestamped samples."""

    def __init__(
        self,
        path: str = "/dev/input/by-id/usb-Wacom_Co._Ltd._Intuos_S_5FH00R2008742-event-mouse",
        clock: clock.MonotonicClock = clock.monotonicClock,
        exclusive: bool = False,
    ):
        self.clock = clock
        try:
            self.dev = evdev.InputDevice(path)
        except FileNotFoundError:
            print("CRITICAL: wacom tablet not found")  # TODO integrate logging
        print(f"INFO: {self.dev.capabilities()=}")  # TODO: put this in log file
        if exclusive:
            self.dev.grab()  # desktop cursor frozen until close()
        self.dropped_events = 0  # overflow canary; should stay 0
        self.is_pressed = False
        # kernel stamps are CLOCK_REALTIME; psycho time is clock.getTime() (== GetSecs).
        # offset = realtime_now - psycho_now, min-of-50 to beat scheduler noise.
        self._offset = min(
            time.clock_gettime(time.CLOCK_REALTIME) - clock.getTime() for _ in range(50)
        )
        self.t0 = clock.getTime()

    def drain(self) -> list[dict]:
        """All reports since last call as (psycho_time, state); [] if nothing new.

        Converts evdev events (data, sync) into "mouse" like events (click, move, etc)

        TODO: kernel buffer may not always be big enough; run background thread
        to empty kernel buffer into growable userspace buffer to avoid losing events.

        """
        samples, state = [], {}
        try:
            # doesn't wait for data to exist, aka a "non-blocking read"
            for ev in self.dev.read():
                if ev.type == evdev.ecodes.EV_SYN:
                    if ev.code == evdev.ecodes.SYN_DROPPED:
                        self.dropped_events += 1  # samples were lost; resync done below
                        state.clear()
                        continue
                    if state:
                        state["TIMESTAMP"] = ev.timestamp() - self._offset
                        samples.append(state)
                        state = {}
                elif ev.type in (evdev.ecodes.EV_ABS, evdev.ecodes.EV_KEY):
                    n = evdev.ecodes.bytype.get(ev.type, {}).get(ev.code, str(ev.code))
                    n = n[0] if isinstance(n, tuple) else n
                    state[n] = ev.value
                    # print(n, ev)
                    if n == "BTN_TOUCH":
                        self.is_pressed = ev.value  # NOTE: this means that drain() must be called before checking
        except BlockingIOError:
            return []
        return samples

    def close(self):
        try:
            self.dev.ungrab()
        except Exception:
            pass
        self.dev.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
