import threading
import time
from collections import deque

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

        self.capabilities: dict[int, list[int] | dict[int, evdev.AbsInfo]] = {
            k: v if all(isinstance(v2, int) for v2 in v) else {t[0]: t[1] for t in v}
            for k, v in self.dev.capabilities().items()
        }
        print(f"INFO: {self.capabilities=}")  # TODO: put this in log file
        assert 3 in self.capabilities.keys(), "Tablet must support EV_ABS event types"
        assert 0 in self.capabilities[3].keys(), "Tablet must support ABS_X event codes"
        assert 1 in self.capabilities[3].keys(), "Tablet must support ABS_Y event codes"
        # x: self.capabilities[3][0] # event type 3, event code 0
        # y: self.capabilities[3][1] # event type 3, event code 1

        if exclusive:
            self.dev.grab()  # desktop cursor frozen until close()
        self.dropped_events = 0  # overflow canary; should stay 0
        self.is_pressed = False
        # kernel stamps are CLOCK_REALTIME; psycho time is clock.getTime() (== GetSecs).
        # offset = realtime_now - psycho_now, min-of-50 to beat scheduler noise.
        self._offset = min(
            time.clock_gettime(time.CLOCK_REALTIME) - clock.getTime() for _ in range(50)
        )
        self.q: deque[evdev.InputEvent] = deque()
        threading.Thread(target=self._reader, name="wacom-reader", daemon=True).start()

    def _reader(self) -> None:
        """SPSC ferry: kernel FIFO -> self.q, blocking.

        read_loop() blocks in poll() on the device fd, so this thread costs
        literally zero wakeups while the pen is idle.
        """
        for ev in self.dev.read_loop():
            self.q.append(ev)
        # except (OSError, ValueError):
        #     # fd closed under us at shutdown, or device unplugged: exit quietly
        #     return

    def drain(self) -> list[dict]:
        """All reports since last call as (psycho_time, state); [] if nothing new.

        Converts evdev events (data, sync) into "mouse" like events (click, move, etc)

        TODO: kernel buffer may not always be big enough; run background thread
        to empty kernel buffer into growable userspace buffer to avoid losing events.

        """
        samples, state = [], {}
        try:
            # doesn't wait for data to exist, aka a "non-blocking read"
            while self.q:
                ev = self.q.popleft()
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
            print("IOERROR, skipping")
            return []
        return samples

    def drain_rescale(self, samples: list[dict] | None = None) -> list[dict]:
        """
        Modifies samples in place
        """
        if samples is None:
            samples = self.drain()
            # print(f"Drained!, {len(samples)=}")

        for idx in range(len(samples)):
            if "ABS_X" in samples[idx]:
                x = (samples[idx]["ABS_X"] - self.capabilities[3][0].max) / (
                    self.capabilities[3][0].max - self.capabilities[3][0].min
                )
                # now rescale to -1, 1
                samples[idx]["ABS_X"] = 2 * (x + 0.5)  # * 2 - 1

            if "ABS_Y" in samples[idx]:
                y = (samples[idx]["ABS_Y"] - self.capabilities[3][1].max) / (
                    self.capabilities[3][1].max - self.capabilities[3][1].min
                )
                samples[idx]["ABS_Y"] = 2 * ((-y) - 0.5)  # -(y * 2 - 1)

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
