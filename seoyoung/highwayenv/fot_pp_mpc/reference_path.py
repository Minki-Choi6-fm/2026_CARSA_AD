"""Global reference path as a polyline, with Frenet projection.

Sign convention (same as fot_rev0): ``d > 0`` is to the LEFT of the
direction of travel.

Any object with the same four members (``length``, ``position_at``,
``signed_delta``, ``project``) can be passed to ``FotPpMpcController`` in
place of ``ReferencePath``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class PathProjection:
    s: float
    d: float
    heading: float


class ReferencePath:
    """Piecewise-linear path through ``(x, y)`` waypoints.

    Waypoints should be dense (<= 1 m apart) and smooth: FOT fits a cubic
    spline through points resampled from this polyline, so corners between
    widely spaced waypoints show up as curvature spikes.

    ``closed=True`` joins the last waypoint back to the first and wraps
    ``s``. An open path is extended in a straight line past both ends, so
    FOT still gets a valid local reference near the end of the path.
    """

    def __init__(self, x, y, closed: bool = False) -> None:
        points = np.column_stack(
            [np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)]
        )
        step = np.hypot(*np.diff(points, axis=0).T)
        points = points[np.concatenate(([True], step > 1e-6))]
        if closed and np.hypot(*(points[-1] - points[0])) <= 1e-6:
            points = points[:-1]
        if len(points) < 2:
            raise ValueError("need at least two distinct waypoints")
        if closed:
            points = np.vstack([points, points[:1]])

        segments = np.diff(points, axis=0)
        self._points = points
        self._seg_len = np.hypot(segments[:, 0], segments[:, 1])
        self._seg_dir = segments / self._seg_len[:, None]
        self._seg_heading = np.arctan2(segments[:, 1], segments[:, 0])
        self._seg_s = np.concatenate(([0.0], np.cumsum(self._seg_len)))
        self.closed = bool(closed)
        self.length = float(self._seg_s[-1])

    @classmethod
    def from_file(cls, file_path, closed: bool = False, delimiter: str = ",") -> "ReferencePath":
        """Load waypoints from a text/CSV file whose first two columns are
        x, y (e.g. ``x,y,z,yaw``). A non-numeric first line is skipped as a
        header."""

        with open(file_path) as handle:
            first = handle.readline().split(delimiter)[0].strip()
        try:
            float(first)
            skip = 0
        except ValueError:
            skip = 1
        data = np.loadtxt(file_path, delimiter=delimiter, skiprows=skip, ndmin=2)
        return cls(data[:, 0], data[:, 1], closed=closed)

    @property
    def waypoints(self) -> np.ndarray:
        return self._points.copy()

    # ------------------------------------------------------------------
    def _locate(self, s: float) -> tuple[int, float]:
        if self.closed:
            s = s % self.length
        i = int(np.searchsorted(self._seg_s, s, side="right") - 1)
        i = min(max(i, 0), len(self._seg_len) - 1)
        # Open path: offset may fall outside [0, seg_len] on the first/last
        # segment, which extends that segment in a straight line.
        return i, float(s - self._seg_s[i])

    def position_at(self, s: float) -> np.ndarray:
        i, offset = self._locate(float(s))
        return self._points[i] + offset * self._seg_dir[i]

    def heading_at(self, s: float) -> float:
        i, _ = self._locate(float(s))
        return float(self._seg_heading[i])

    def signed_delta(self, s_a: float, s_b: float) -> float:
        """``s_a - s_b``; wrapped to ``[-length/2, length/2)`` on a closed path."""

        delta = float(s_a) - float(s_b)
        if self.closed:
            half = 0.5 * self.length
            delta = (delta + half) % self.length - half
        return float(delta)

    def project(
        self,
        x: float,
        y: float,
        yaw: Optional[float] = None,
        s_hint: Optional[float] = None,
        search_window_m: float = 30.0,
        heading_weight: float = 2.0,
        fallback_distance_m: float = 5.0,
    ) -> PathProjection:
        """Nearest point on the path.

        ``yaw`` adds a heading-mismatch penalty (disambiguates paths that
        pass close to themselves); ``s_hint`` (e.g. the previous ego ``s``)
        restricts the match to ``+-search_window_m`` around it unless the
        match there is more than ``fallback_distance_m`` away.
        """

        p = np.array([float(x), float(y)])
        rel = p - self._points[:-1]
        along = np.einsum("ij,ij->i", rel, self._seg_dir)
        lower = np.zeros_like(along)
        upper = self._seg_len.copy()
        if not self.closed:
            lower[0] = -np.inf
            upper[-1] = np.inf
        along = np.clip(along, lower, upper)
        foot = self._points[:-1] + along[:, None] * self._seg_dir
        dist = np.hypot(*(p - foot).T)

        score = dist
        if yaw is not None:
            mismatch = np.abs((float(yaw) - self._seg_heading + np.pi) % (2.0 * np.pi) - np.pi)
            score = dist + heading_weight * mismatch

        best = int(np.argmin(score))
        if s_hint is not None:
            gap = self._seg_s[:-1] + along - float(s_hint)
            if self.closed:
                half = 0.5 * self.length
                gap = (gap + half) % self.length - half
            window = np.abs(gap) <= search_window_m
            if np.any(window):
                local = int(np.flatnonzero(window)[np.argmin(score[window])])
                if dist[local] <= fallback_distance_m:
                    best = local

        d = float(self._seg_dir[best, 0] * rel[best, 1] - self._seg_dir[best, 1] * rel[best, 0])
        s = float(self._seg_s[best] + along[best])
        if self.closed:
            s = s % self.length
        return PathProjection(s=s, d=d, heading=float(self._seg_heading[best]))
