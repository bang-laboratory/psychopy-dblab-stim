#!/usr/bin/env python3

import base64
import io
import itertools
import logging
import sys

# from typing import Generator
import numpy as np
from psychopy.core import Clock

# from psychopy.event import Mouse
from psychopy.visual import Window
from psychopy.visual.basevisual import (
    BaseVisualStim,
    ColorMixin,
    ContainerMixin,
    DraggingMixin,
    # WindowMixin,
)
from psychopy.visual.circle import Circle
from psychopy.visual.shape import ShapeStim

from .wacom import WacomPen

logger = logging.getLogger(__name__)
logger.debug("Imported DrawCircle")


class DrawingCircle(BaseVisualStim, DraggingMixin, ColorMixin, ContainerMixin):
    """Combined visual stimulus and mouse input

    Shows a thick circular outline and records wacom evdev samples to track drawing.
    Saves all available wacom data, but only displays

    """

    def __init__(
        self,
        win: Window,
        wacom: WacomPen,
        clock: Clock,
        radius=4,
        fillColor="black",
        backgroundColor="grey",
        circleWidth=7,
        lineWidth=3,
        pos=(0, 0),
        lineColor="white",
        drawing_data_names: tuple[str] = (
            "TIMESTAMP",
            "ABS_X",
            "ABS_Y",
            "ABS_DISTANCE",
            "ABS_PRESSURE",
            "touch",
            "BTN_STYLUS",
            "BTN_STYLUS_2",
            "rotation",
            "rotation_progress",
            "segment",
        ),
        #
        # unused/unpassed args to Circle():
        #
        # radius=0.5,
        # edges="circle",
        # units="",
        # lineWidth=1.5,
        # lineColor=None,
        # colorSpace="rgb",
        # pos=(0, 0),
        # size=1.0,
        # anchor=None,
        # ori=0.0,
        # opacity=None,
        # contrast=1.0,
        # depth=0,
        # interpolate=True,
        # draggable=False,
        # name=None,
        # autoLog=None,
        # autoDraw=False,
        # # legacy
        # lineRGB=undefined,
        # fillRGB=undefined,
        # color=undefined,
        # fillColorSpace=undefined,
        # lineColorSpace=undefined,
    ):

        self.win: Window = win
        self.wacom: WacomPen = wacom
        self.clock: Clock = clock

        self.drawing_data_names: tuple[str] = drawing_data_names

        self.radius = radius
        self.fillColor = fillColor
        self.backgroundColor = backgroundColor
        self.circleWidth = circleWidth
        self.lineWidth = lineWidth
        self.lineColor = lineColor
        self.pos = pos

        self.inner_circle = Circle(
            win, radius=radius, fillColor=backgroundColor, pos=pos
        )
        self.outer_circle = Circle(
            win, radius=radius + circleWidth, fillColor=fillColor, pos=pos
        )

        self._touch = 0
        self.reset_drawing()

    def handle_record_drawing(self):
        """
        Called once per frame just before win.flip()
        """
        # wacom.drain() must be called before checking if pen is pressed down
        samples = self.wacom.drain_rescale()
        # 1. store data, advance segment counter
        logger.debug(f"Receiving {len(samples)=} samples")
        for sample in samples:
            self.wacom_data.extend(sample)
            if "ABS_PRESSURE" in sample:
                # new pressure info has arrived in this sample.
                # two scenarios rejected now:
                # a) we are not touching
                # b) the pressure value hasn't changed since last sample (fuzz)
                #
                # NOTE: Could put an EPSILON here?
                # logger.debug(f"{sample['ABS_PRESSURE']=}")
                self._touch = int(sample["ABS_PRESSURE"] > 0)
                # logger.debug(
                #     f"{sample['ABS_PRESSURE']=}, {len(self.wacom_data)=}, {self._touch=}, {self.wacom_data[-2, 5]=}"
                # )
            if self._touch and (
                # first sample         or        prev sample was not pressed
                len(self.wacom_data) == 1 or not self.wacom_data[-2, 5]
            ):
                # new line
                # logger.debug("New line!")
                prev_seg = self.wacom_data[-2, 10] if len(self.wacom_data) > 1 else 0
                self.wacom_data[-1, 10] = prev_seg + 1
            self.wacom_data[-1, 5] = self._touch
            rotation = np.atan2(self.wacom_data[-1, 1], self.wacom_data[-1, 2])
            self.wacom_data[-1, 8:10] = (
                rotation,
                self._wrap_angle(
                    rotation - self.wacom_data[-2, 8] if len(self.wacom_data) > 1 else 0
                ),
            )

        # touch state
        # touch = len(self.wacom_data) > 0 and bool(self.wacom_data[-1, 5])
        # self.in_ongoing_line = touch  # or keep your enter/leave logging via transitions

        # maintain list of segment stims for drawing the lines
        if len(self.wacom_data) > 0:
            # logger.debug(
            #     f"checking to fill up stim while {len(self.segments_stim)=}, <= {self.wacom_data[-1, 10]}"
            # )
            while len(self.segments_stim) <= (self.wacom_data[-1, 10] - 1):
                self.segments_stim.append(
                    ShapeStim(
                        self.win,
                        closeShape=False,
                        lineWidth=self.__dict__["borderWidth"],
                        lineColor=self.lineColor,
                        units="norm",
                        autoLog=False,
                    )
                )

    @staticmethod
    def _wrap_angle(delta: float) -> float:
        """Shortest signed angular difference, wrapped to (-pi, pi]."""
        return (delta + np.pi) % (2 * np.pi) - np.pi

    def has_drawing_samples(self) -> bool:
        return len(self.wacom_data) > 0 and self.wacom_data[:, 5].any()

    def first_touch_edge_timestamp(
        self, edge: str, not_before: float | None = None
    ) -> float:
        """TIMESTAMP (col 0) of the first pen-down ("down") or first pen-lift
        ("up") row; NaN if that edge never occurred."""
        data = self.wacom_data[:, :]
        if not_before is not None:
            data = data[data[:, 0] >= not_before, :]
        touch = data[:, 5] != 0
        if edge == "down":
            idx = np.flatnonzero(touch)
            return data[idx[0], 0] if len(idx) else float("nan")
        if edge == "up":
            down = np.flatnonzero(touch)
            if not len(down):
                return float("nan")
            up = np.flatnonzero(~touch[down[0] :])
            return data[down[0] + up[0], 0] if len(up) else float("nan")
        raise ValueError(f"edge must be 'down' or 'up', got {edge!r}")

    def drawing_correct_direction(self, desired_direction: str) -> bool:
        if len(self.wacom_data) < 2:
            return False  # not enough samples to determine direction
        match desired_direction:
            case "clockwise":
                return self.wacom_data[-1, 9] > 0
            case "counterclockwise":
                return self.wacom_data[-1, 9] < 0
            case _:
                raise KeyError

    def reset_drawing(self, reset_touch: bool = False):

        # empty input buffer
        samples = self.wacom.clear()
        for sample in samples:
            if "ABS_PRESSURE" in sample:
                self._touch = int(sample["ABS_PRESSURE"] > 0)

        # reset vertice buffers
        self.wacom_data = GrowablePoints(
            self.drawing_data_names,
            capacity=2048,
        )
        # self.n_segments = 0
        self.segments_stim = []

        logger.debug(f"reset_drawing(), {self._touch=}")
        if reset_touch:
            logger.debug("... with reset_touch=True")
            self._touch = 0

    def draw(self, win=None, keepMatrix=False):
        """once-per-frame tick, handles both drawing stimuli to screen and recording of drawing input

        NOTE: must be called every frame
        """
        self.outer_circle.draw(win, keepMatrix)
        self.inner_circle.draw(win, keepMatrix)
        self.handle_record_drawing()
        # logger.info(
        #     f"attempting to draw, {len(self.wacom_data)=},  {self.wacom_data._buf.shape=}"
        # )
        #
        if len(self.segments_stim) == 0:
            return

        if len(self.wacom_data) > 0 and self._touch:
            data = self.wacom_data[:, :]
            mask = (data[:, 5] != 0) & (data[:, 10] == data[-1, 10])
            if mask.any():
                self.segments_stim[-1].vertices = data[mask, 1:3]

        for stim in self.segments_stim:
            stim.draw(win, keepMatrix)


class GrowablePoints:
    """Extendable numpy array with preallocation starting with *capacity*
    elements allocated. When the user tries to set an item with a higher index
    than already allocated, double the size.
    """

    __slots__ = ("_buf", "_n")

    def __init__(
        self,
        names: tuple[str],
        capacity: int = 64,
        dtype: list[tuple] | None = None,
    ):
        if dtype is None:
            dtype = [(name, np.float64) for name in names]
        self._buf = np.zeros(capacity, dtype=dtype).view(np.recarray)
        self._n = 0

    # def __setitem__(self, i, value):
    #     # print(f"{type(i)=}")
    #     # new_max, cols = i

    #     match i:
    #         case int() | np.integer():
    #             new_max, cols = i, None

    #         # case np.record():
    #         #     self[self._n] = tuple(value)  # strip the structured dtype
    #         case tuple():
    #             new_max, cols = i
    #             # TODO: are there more cases hiding here than just "arr[-1, 8:9] = value"?
    #         case _:
    #             raise KeyError(f"unsupported index {i!r}")

    #     if new_max >= len(self._buf):  # geometric grow
    #         self._grow(max(new_max + 1, len(self._buf) * 2))
    #     if new_max >= self._n:
    #         self._n = new_max + 1

    #     view = self._buf.view((np.float64, len(self._buf.dtype)))
    #     view[i] = value
    #     # print("has COLS case")
    #     # print(f"{view=}")
    #     # print(f"{i=}")
    #     # print(f"{view[i]=}")

    def __setitem__(self, i, value):
        self._buf[: self._n].view((np.float64, len(self._buf.dtype)))[i] = value

    def __getitem__(self, i):
        """pretends to be a standard 2d ndarray"""
        return self._buf.view((np.float64, len(self._buf.dtype)))[: self._n, :][i]

    def _grow(self, cap):
        # logger.debug(f"GROWING from {self._n} to {cap}")
        new = np.zeros(cap, dtype=self._buf.dtype).view(np.recarray)
        new[: len(self._buf)] = self._buf
        self._buf = new

    @property
    def view(self):  # zero-copy valid region
        return self._buf[: self._n]

    def __len__(self):
        return self._n

    def append(self, value):
        # logger.info(f"{type(value)=}")
        match value:
            case tuple() | np.ndarray():
                # logger.info(f"{type(self._buf)=}")
                row = value
            case np.record():
                row = tuple(value)
            case dict():
                row = tuple(value.get(name, 0) for name in self._buf.dtype.names)
            case _:
                raise TypeError(
                    "Only appending of a tuple, record, or a dict is supported"
                )

        #     if new_max >= len(self._buf):  # geometric grow
        #         self._grow(max(new_max + 1, len(self._buf) * 2))
        #     if new_max >= self._n:
        #         self._n = new_max + 1
        #
        if self._n >= len(self._buf):  # geometric grow
            self._grow(len(self._buf) * 2)
        self._buf[self._n] = row  # recarray handles the field-order assignment
        self._n += 1

    def extend(self, value: dict):
        """Like append, but use the previous row as the default values when not all keys are provided"""
        # assert isinstance(value, dict)
        # logger.info(value)
        if self._n == 0:
            data = value
        else:
            # copy from previous row
            data = dict(zip(self._buf.dtype.names, self._buf[self._n - 1].tolist()))
            # logger.debug(f"extending with: {data=}")
            for name in self._buf.dtype.names:
                if name in value.keys():
                    data[name] = value[name]
        self.append(data)

    def __str__(self) -> str:
        with np.printoptions(threshold=sys.maxsize, linewidth=sys.maxsize):
            return np.array_repr(self.view)

    def __repr__(self) -> str:
        return str(self)

    def export(self) -> str:
        """
        Save data as a base64-encoded string that's safe to embed somewhere and read back

        example import code:
        np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False)
        """
        buf = io.BytesIO()
        np.save(buf, self.view, allow_pickle=False)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def serialise_segment_list(segments: list[GrowablePoints]) -> str:
    buf = io.BytesIO()
    np.savez(buf, *(segment.view for segment in segments))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def deserialise_segment_list(str_) -> list[np.ndarray]:
    z = np.load(io.BytesIO(base64.b64decode(str_)))
    return [z[name] for name in z.files]
