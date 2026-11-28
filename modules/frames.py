"""Transforms between the base map image (where localization runs) and a Track."""
import numpy as np


class ImageFrame:
    """
    Maps poses on the base map image into the metric frame of the Track that was
    built from that same image with Track.from_image().

    Image poses are (u, v, theta): u = column and v = row in pixels, with theta
    measured in those coordinates, atan2(dv, du) (clockwise on screen).
    """

    def __init__(self, track, shift=lambda x: np.fliplr(x.T)):
        """`shift` must be the same one given to Track.from_image()."""
        if track.track_img is None or track.rmean is None:
            raise ValueError("ImageFrame needs a Track built with Track.from_image()")

        # Recover pixel = J @ index + origin for the flip/transpose done by `shift`.
        rows, cols = np.indices(track.track_img.shape[:2])
        rows, cols = shift(rows), shift(cols)
        pixel = lambda i, j: np.array([cols[i, j], rows[i, j]], dtype=float)
        origin = pixel(0, 0)
        J = np.column_stack([pixel(1, 0) - origin, pixel(0, 1) - origin])

        # Track.from_image: track_xy = index * px2m_ratio - rmean
        self._A = track.px2m_ratio * np.linalg.inv(J)
        self._b = -self._A @ origin - track.rmean

    def pose_to_track(self, u, v, theta):
        """Image pose -> (x [m], y [m], yaw [rad]) in the track frame."""
        x, y = self._A @ [u, v] + self._b
        hx, hy = self._A @ [np.cos(theta), np.sin(theta)]
        return float(x), float(y), float(np.arctan2(hy, hx))

    def points_to_image(self, xy):
        """(N, 2) track points -> (N, 2) pixel (u, v), e.g. for drawing overlays."""
        return (np.atleast_2d(xy) - self._b) @ np.linalg.inv(self._A).T