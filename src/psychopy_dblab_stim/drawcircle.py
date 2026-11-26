#!/usr/bin/env python3

import base64
import io
import sys
from typing import Generator

import numpy as np
from psychopy import logging
from psychopy.core import Clock
from psychopy.event import Mouse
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
# print("Imported drawcircle")
# logging.console.setLevel(logging.DEBUG)


def calc_angle_from_pos(coords: tuple, origin: tuple = (0, 0)) -> float:
    return np.arctan2(coords[0] - origin[0], coords[0] - origin[0])


class DrawingCircle(BaseVisualStim, DraggingMixin, ColorMixin, ContainerMixin):
    """Combined visual stimulus and mouse input

    Shows a thick circular outline and records "mouse" positions to emulate
    drawing. Intended to use with a wacom tablet.

    TODO(performance): The vertices for each segment is a numpy ndarray (good)
    but they are stored in a bunch of native python lists (bad for
    cache-locality at least)

    FIXME(performance): It could still be 1 vertice buffer with the segments
    just indexing in to it

    TODO(performance): does it even make sense to preallocate everything?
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
            "BTN_TOUCH",
            "BTN_STYLUS",
            "BTN_STYLUS_2",
            "rotation",
            "rotation_progress",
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

        # print("Entering DrawCircle.__init__")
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

        # print("Basic setup for DrawCircle.__init__")

        self.inner_circle = Circle(
            win, radius=radius, fillColor=backgroundColor, pos=pos
        )
        self.outer_circle = Circle(
            win, radius=radius + circleWidth, fillColor=fillColor, pos=pos
        )

        self.reset_drawing()
        # print("Exiting DrawCircle.__init__")

    def handle_record_drawing(self):
        # wacom.drain() must be called before checking if pen is pressed down
        samples = self.wacom.drain_rescale()
        if self.wacom.is_pressed:
            if (
                not self.in_ongoing_line
            ):  # frame by frame state of "am i drawing a line"
                self.in_ongoing_line = True
                self.drawing_vertices.append(
                    GrowablePoints(
                        self.drawing_data_names,
                        capacity=256,
                    )
                )
                self.segments_stim.append(
                    ShapeStim(
                        self.win,
                        closeShape=False,
                        lineWidth=self.__dict__["borderWidth"],
                        lineColor=self.lineColor,
                        units="norm",
                    )
                )
            elif len(self.drawing_vertices) == 0:
                self.drawing_vertices.append(
                    GrowablePoints(
                        self.drawing_data_names,
                        capacity=256,
                    )
                )
                self.segments_stim.append(
                    ShapeStim(
                        self.win,
                        closeShape=False,
                        lineWidth=self.__dict__["borderWidth"],
                        lineColor=self.lineColor,
                        units="norm",
                    )
                )

            # pos = self.mouse.getPos()

            # TODO calculate rotation on whole array somewhere; there will be multiple samples per frame
            # rotation = np.atan2(*pos)
            # rotation_direction = self._calc_rotation_progress(rotation)
            # print(
            #     f"{pos=}, {rotation=}, {rotation_direction=}, {self.in_ongoing_line=}, {len(self.drawing_vertices)=}"
            # )
            # print(self.drawing_vertices[-1]._buf.shape)
            # print(samples)
            for sample in samples:
                # newelem = [
                #     sample[0],
                #     *sample[1].values(),
                #     0,
                #     0,
                # ]  # unpack tuple of (t, {data})
                if "ABS_X" in sample.keys() and "ABS_Y" in sample.keys():
                    self.drawing_vertices[-1].append(sample)  # TODO: add rotation
                    logger.debug(sample)
            #    (
            #         *pos,  # idx 0,1
            #         self.clock.getTime(),  # idx 2
            #         # rotation,  # idx 3
            #         # rotation_direction,  # idx 4
            #     )
            # )
        else:
            if self.in_ongoing_line:
                self.in_ongoing_line = False

    def _calc_rotation_progress(self, new_rotation: tuple) -> float | None:
        current_segment = self.drawing_vertices[-1]
        if len(current_segment) > 0:
            prev_rotation = current_segment[-1, 3]
            return (new_rotation - prev_rotation + np.pi) % (2 * np.pi) - np.pi

    def has_samples(self) -> bool:
        return (len(self.drawing_vertices) > 0) and (len(self.drawing_vertices[0]) > 0)

    def drawing_correct_direction(self, desired_direction: str) -> bool:
        if len(self.drawing_vertices[-1]) < 2:
            return False  # not enough samples to determine direction
        match desired_direction:
            case "clockwise":
                return self.drawing_vertices[-1][-1, 4] > 0
            case "counterclockwise":
                return self.drawing_vertices[-1][-1, 4] < 0
            case _:
                raise KeyError

    def reset_drawing(
        self,
    ):

        # reset vertice buffers
        self.drawing_vertices = []
        self.segments_stim = []

        self.in_ongoing_line = False

    def draw(self, win=None, keepMatrix=False):
        """once-per-frame tick, handles both drawing stimuli to screen and recording of drawing input

        NOTE: must be called every frame
        """
        self.outer_circle.draw(win, keepMatrix)
        self.inner_circle.draw(win, keepMatrix)
        self.handle_record_drawing()
        if len(self.segments_stim) > 0:
            self.segments_stim[-1].vertices = self.drawing_vertices[-1][:, 1:3]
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

    def __setitem__(self, i, value):
        assert not isinstance(i, slice), "Slice assignments not supported"
        if i >= len(self._buf):  # geometric grow
            self._grow(max(i + 1, len(self._buf) * 2))
        if i >= self._n:
            self._n = i + 1
        self._buf[i] = value

    def _grow(self, cap):
        # logger.debug(f"GROWING from {self._n} to {cap}")
        new = np.zeros(cap, dtype=self._buf.dtype).view(np.recarray)
        new[: len(self._buf)] = self._buf
        self._buf = new

    @property
    def view(self):  # zero-copy valid region
        return self._buf[: self._n]

    def __getitem__(self, i):
        """pretends to be a standard 2d ndarray"""
        return self._buf.view((np.float64, len(self._buf.dtype)))[: self._n, :][i]

    def __len__(self):
        return self._n

    def append(self, value):
        match value:
            case tuple():
                self[self._n] = value
            case dict():
                self[self._n] = tuple(
                    value.get(name, 0) for name in self._buf.dtype.names
                )
            case _:
                raise TypeError("Only appending of a tuple or a dict is supported")

    def extend(self, value: dict):
        """Like append, but use the previous row as the default values when not all keys are provided"""
        # assert isinstance(value, dict)
        if self._n == 0:
            self.append(value)
        else:
            data = self[self._n - 1]
            for i, name in enumerate(self._buf.dtype.names):
                if name in value.keys():
                    data[i] = value[name]
            self[self._n] = data


def serialise_segment_list(segments: list[GrowablePoints]) -> str:
    buf = io.BytesIO()
    np.savez(buf, *(segment.view for segment in segments))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def deserialise_segment_list(str_) -> list[np.ndarray]:
    z = np.load(io.BytesIO(base64.b64decode(str_)))
    return [z[name] for name in z.files]
