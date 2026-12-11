import fcntl
import logging
import struct
import threading
import time
from collections import deque

import evdev
from psychopy import clock

logger = logging.getLogger(__name__)


EVIOCSCLOCKID = 0x400445A0  # _IOC(_IOC_WRITE, 'E', 0xa0, sizeof(unsigned int))


class WacomPen:  # TODO: subclass from and live up to API of psychopy.event.mouse
    """frame-drained pen input: drain() once per frame, kernel-timestamped samples."""

    def __init__(
        self,
        clock: clock.MonotonicClock = clock.monotonicClock,
        exclusive: bool = False,
    ):
        self.clock = clock
        self.dev = _find_wacom_pen()
        fcntl.ioctl(
            self.dev.fd,
            EVIOCSCLOCKID,
            struct.pack("I", time.CLOCK_MONOTONIC),
            True,
        )

        self.capabilities: dict[int, list[int] | dict[int, evdev.AbsInfo]] = {
            k: v if all(isinstance(v2, int) for v2 in v) else {t[0]: t[1] for t in v}
            for k, v in self.dev.capabilities().items()
        }
        logger.info(f"{self.capabilities=}")
        assert 3 in self.capabilities.keys(), "Tablet must support EV_ABS event types"
        assert 0 in self.capabilities[3].keys(), "Tablet must support ABS_X event codes"
        assert 1 in self.capabilities[3].keys(), "Tablet must support ABS_Y event codes"
        logger.info(f"X capabilities: {self.capabilities[3][0]}")
        logger.info(f"Y capabilities: {self.capabilities[3][1]}")
        # x: self.capabilities[3][0] # event type 3, event code 0
        # y: self.capabilities[3][1] # event type 3, event code 1

        if exclusive:
            self.dev.grab()  # desktop cursor frozen until close()
        self.dropped_events = 0  # overflow canary; should stay 0
        self.is_pressed = False

        t0 = clock.getLastResetTime()
        delta = time.clock_gettime(time.CLOCK_REALTIME) - time.clock_gettime(
            time.CLOCK_MONOTONIC
        )
        self._offset = t0 - delta
        # self._offset = time.clock_gettime(time.CLOCK_MONOTONIC) - clock.getTime()

        self.q: deque[evdev.InputEvent] = deque(
            maxlen=300 * 60 * 10  # fps * seconds/minute * minutes
        )
        self._state = {}

        self._reader_error: BaseException | None = None
        self._reader_thread = threading.Thread(
            target=self._reader, name="wacom-reader", daemon=True
        )
        self._reader_thread.start()

    def _reader(self) -> None:
        """SPSC ferry: kernel FIFO -> self.q, blocking.

        read_loop() blocks in poll() on the device fd, so this thread costs
        literally zero wakeups while the pen is idle.
        """
        import logging

        logger = logging.getLogger(__name__)
        logger.debug("reading thread started")
        try:
            for ev in self.dev.read_loop():
                # logger.debug(ev)
                self.q.append(ev)

        except BaseException as e:
            self._reader_error = e
            logger.exception("reader thread died")
        # except (OSError, ValueError):
        #     # fd closed under us at shutdown, or device unplugged: exit quietly
        #     return

    @property
    def reader_alive(self) -> bool:
        return self._reader_error is None and self._reader_thread.is_alive()

    def drain(self) -> list[dict]:
        """All reports since last call as (psycho_time, state); [] if nothing new.

        Converts evdev events (data, sync) into "mouse" like events (click, move, etc)
        """

        if self._reader_error is not None:
            raise RuntimeError("Wacom reader thread died") from self._reader_error

        samples = []
        # consume events from deque, which is filled up by a background thread
        while self.q:
            ev = self.q.popleft()
            # TODO: is there a bug where there is an unfinished event in the
            # queue, but we finish drain() and then in the next frame (drain
            # call) we get an EV_SYN without its corresponding data?
            # logger.debug(ev)
            if ev.type == evdev.ecodes.EV_SYN:
                if ev.code == evdev.ecodes.SYN_DROPPED:
                    self.dropped_events += 1  # samples were lost; resync done below
                    self._state = {}
                    logger.debug(f"Dropped a wacom event. {self.dropped_events=}")
                    continue
                if self._state:
                    self._state["TIMESTAMP"] = ev.timestamp() - self._offset
                    samples.append(self._state)
                    self._state = {}
            elif ev.type in (evdev.ecodes.EV_ABS, evdev.ecodes.EV_KEY):
                n = evdev.ecodes.bytype.get(ev.type, {}).get(ev.code, str(ev.code))
                n = n[0] if isinstance(n, tuple) else n
                self._state[n] = ev.value
                if n == "BTN_TOUCH":
                    # NOTE: this means that drain() must be called before checking
                    self.is_pressed = ev.value
            # don't do anything with EV_MISC events
        logger.debug(f"Processed {len(samples)} evdev samples")
        return samples

    def drain_rescale(self, samples: list[dict] | None = None) -> list[dict]:
        """
        Modifies samples in place
        """
        if samples is None:
            samples = self.drain()

        for idx in range(len(samples)):
            if "ABS_X" in samples[idx]:
                x = (samples[idx]["ABS_X"] - self.capabilities[3][0].max) / (
                    self.capabilities[3][0].max - self.capabilities[3][0].min
                )
                # now rescale to -1, 1 as expected by psychopy
                samples[idx]["ABS_X"] = 2 * (x + 0.5)

            if "ABS_Y" in samples[idx]:
                y = (samples[idx]["ABS_Y"] - self.capabilities[3][1].max) / (
                    self.capabilities[3][1].max - self.capabilities[3][1].min
                )
                samples[idx]["ABS_Y"] = 2 * ((-y) - 0.5)

        return samples

    def clear(self):
        self._state = {}
        return self.drain()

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


def _find_wacom_pen() -> evdev.InputDevice:
    """Find the pen (digitizer) interface of any connected Wacom tablet."""
    for path in evdev.list_devices():
        try:
            dev = evdev.InputDevice(path)
        except OSError:
            continue
        if "wacom" not in (dev.name or "").lower():
            continue
        abs_caps = dev.capabilities(absinfo=False).get(evdev.ecodes.EV_ABS, ())
        # logger.info(f"{path}, {abs_caps}")
        if evdev.ecodes.ABS_PRESSURE in abs_caps and evdev.ecodes.ABS_X in abs_caps:
            logger.debug("Wacom pen identified at " + str(path))
            return dev
    raise RuntimeError("No Wacom pen digitizer found (is the tablet connected?)")
