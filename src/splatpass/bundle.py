"""Bundle adjustment: refine one lens, the camera poses and the points together.

Levenberg-Marquardt with a fixed pinhole lens and no distortion. The points are eliminated (Schur
complement), so what is left to solve is one small dense matrix. The pixels of the tracks are
counted from the image centre here.
"""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from splatpass.scene import Tracks

DTYPE = torch.float64
BLOCK = 4096
"""Points eliminated at once; bounds the memory."""


@dataclass
class State:
    """Unknowns of the solve."""

    rotation: Tensor
    """Frames x 3 x 3, world to camera."""
    center: Tensor
    focal: Tensor
    points: Tensor
    focal_held: bool = False
    """Keep the focal length as it is, for a lens that is known."""

    def project(self, tracks: Tracks) -> tuple[Tensor, Tensor]:
        """Camera space position and pixel of every sighting."""
        offset = self.points[tracks.point] - self.center[tracks.frame]
        local = (self.rotation[tracks.frame] @ offset[..., None])[..., 0]
        return local, self.focal * local[:, :2] / local[:, 2:].clamp_min(1e-6)

    def errors(self, tracks: Tracks) -> tuple[Tensor, Tensor]:
        """Reprojection error in pixels and depth of every sighting."""
        local, pixel = self.project(tracks)
        return (pixel - tracks.xy).norm(dim=-1), local[:, 2]


@dataclass
class _Normal:
    """Normal equations of one step, with the points kept apart."""

    camera: Tensor
    camera_focal: Tensor
    camera_gradient: Tensor
    point: Tensor
    point_gradient: Tensor
    cross: Tensor
    cross_focal: Tensor
    focal: Tensor
    focal_gradient: Tensor


def sum_by(index: Tensor, values: Tensor, count: int) -> Tensor:
    """Add up the rows of `values` that share an index."""
    total = torch.zeros(count, *values.shape[1:], device=values.device, dtype=values.dtype)
    return total.index_add_(0, index, values)


def _cross_matrix(vector: Tensor) -> Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    entries = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1)
    return entries.reshape(*vector.shape[:-1], 3, 3)


def rotation_from_vector(vector: Tensor) -> Tensor:
    """Rotation matrices from axis times angle (Rodrigues)."""
    angle = vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cross = _cross_matrix(vector / angle)
    angle = angle[..., None]
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype)
    return identity + angle.sin() * cross + (1 - angle.cos()) * cross @ cross


def _cost(state: State, tracks: Tracks, scale: float) -> Tensor:
    # Cauchy: wrong matches lose their weight.
    error, _ = state.errors(tracks)
    return torch.log1p(error**2 / scale**2).sum() * scale**2


def _linearize(state: State, tracks: Tracks, scale: float) -> _Normal:
    frames, points = len(state.center), len(state.points)
    local, pixel = state.project(tracks)
    residual = pixel - tracks.xy
    weight = (1 / (1 + (residual**2).sum(-1) / scale**2)).sqrt()[:, None, None]
    depth = local[:, 2].clamp_min(1e-6)
    lens = torch.zeros(len(depth), 2, 3, device=depth.device, dtype=DTYPE)
    lens[:, 0, 0] = lens[:, 1, 1] = state.focal / depth
    lens[:, :, 2] = -state.focal * local[:, :2] / depth[:, None] ** 2
    by_point = lens @ state.rotation[tracks.frame]
    # A camera moves by a small turn of its own space, then by a shift of its centre.
    by_camera = torch.cat([-lens @ _cross_matrix(local), -by_point], -1) * weight
    by_point = by_point * weight
    by_focal = (pixel / state.focal)[..., None] * weight * (not state.focal_held)
    error = residual[..., None] * weight
    return _Normal(
        camera=sum_by(tracks.frame, by_camera.mT @ by_camera, frames),
        camera_focal=sum_by(tracks.frame, by_camera.mT @ by_focal, frames),
        camera_gradient=sum_by(tracks.frame, by_camera.mT @ error, frames),
        point=sum_by(tracks.point, by_point.mT @ by_point, points),
        point_gradient=sum_by(tracks.point, by_point.mT @ error, points),
        cross=by_camera.mT @ by_point,
        cross_focal=sum_by(tracks.point, by_focal.mT @ by_point, points),
        focal=(by_focal**2).sum(),
        focal_gradient=(by_focal * error).sum(),
    )


def _reduce(
    normal: _Normal,
    state: State,
    tracks: Tracks,
    starts: Tensor,
    damping: float,
    precision: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor]:
    """Remove the points from the damped equations. The rows of `tracks` are sorted by point.

    Returns:
        The matrix and right side left for the cameras and the focal, and the inverted roots of
        the point blocks, to find the points again.
    """
    frames, points = len(state.center), len(state.points)
    size = 6 * frames + 1
    device = state.center.device
    diagonal = torch.diagonal(normal.point, dim1=1, dim2=2)
    lower = torch.linalg.cholesky(normal.point + torch.diag_embed(diagonal * damping + 1e-9))
    identity = torch.eye(3, device=device, dtype=DTYPE).expand(points, 3, 3)
    inverse = torch.linalg.solve_triangular(lower, identity, upper=False)
    reduced_gradient = inverse @ normal.point_gradient

    matrix = torch.zeros(size, size, device=device, dtype=DTYPE)
    right = torch.zeros(size, 1, device=device, dtype=DTYPE)
    index = torch.arange(6 * frames, device=device).view(frames, 6)
    matrix[index[:, :, None], index[:, None, :]] = normal.camera
    matrix[:-1, -1:] = normal.camera_focal.reshape(-1, 1)
    matrix[-1:, :-1] = normal.camera_focal.reshape(1, -1)
    matrix[-1, -1] = normal.focal
    right[:-1] = normal.camera_gradient.reshape(-1, 1)
    right[-1] = normal.focal_gradient
    matrix.diagonal().mul_(1 + damping).add_(1e-9)

    cross = normal.cross @ inverse[tracks.point].mT
    cross_focal = normal.cross_focal @ inverse.mT
    for first in range(0, points, BLOCK):
        last = min(points, first + BLOCK)
        rows = slice(int(starts[first]), int(starts[last]))
        block = torch.zeros(frames, last - first, 6, 3, device=device, dtype=DTYPE)
        block[tracks.frame[rows], tracks.point[rows] - first] = cross[rows]
        block = block.permute(0, 2, 1, 3).reshape(6 * frames, -1)
        block = torch.cat([block, cross_focal[first:last].reshape(1, -1)])
        rounded = block.to(precision)
        matrix -= (rounded @ rounded.T).to(DTYPE)
        right -= block @ reduced_gradient[first:last].reshape(-1, 1)
    return matrix, right, inverse


def _damped_step(
    normal: _Normal, state: State, tracks: Tracks, starts: Tensor, damping: float
) -> State | None:
    """Solve the damped equations. The rows of `tracks` must be sorted by point."""
    frames, points = len(state.center), len(state.points)
    # The product of the elimination is the slow part and 32 bits are enough for a step.
    matrix, right, inverse = _reduce(normal, state, tracks, starts, damping, torch.float32)
    factor, failed = torch.linalg.cholesky_ex(matrix)
    if int(failed):
        return None
    step = -torch.cholesky_solve(right, factor)
    camera_step = step[:-1].view(frames, 6, 1)
    back = sum_by(tracks.point, normal.cross.mT @ camera_step[tracks.frame], points)
    back = back + normal.cross_focal.mT * step[-1]
    point_step = -(inverse.mT @ (inverse @ (normal.point_gradient + back)))[..., 0]
    return replace(
        state,
        rotation=rotation_from_vector(camera_step[:, :3, 0]) @ state.rotation,
        center=state.center + camera_step[:, 3:, 0],
        focal=state.focal + step[-1, 0],
        points=state.points + point_step,
    )


def _point_starts(tracks: Tracks, points: int) -> Tensor:
    """First row of every point in tracks sorted by point, and the end."""
    numbers = torch.arange(points + 1, device=tracks.point.device)
    return torch.searchsorted(tracks.point.contiguous(), numbers)


def adjust(
    state: State,
    tracks: Tracks,
    scales: tuple[float, ...],
    steps: int,
    tolerance: float = 1e-5,
) -> tuple[State, Tracks]:
    """Refine the lens, the poses and the points to fit the tracks.

    Args:
        state: First guess, in 64 bit floats on the device of the tracks.
        tracks: Sightings, with pixels counted from the image centre.
        scales: Errors in pixels above which a sighting loses weight, from loose to tight.
        steps: Most steps at each scale.
        tolerance: A step that lowers the cost by a smaller share ends its scale. It is counted only
            once the damping is low, else a flat valley looks like the bottom.

    Returns:
        The solution, and the tracks sorted by point.
    """
    order = tracks.point.argsort(stable=True)
    tracks = Tracks(tracks.frame[order], tracks.point[order], tracks.xy[order])
    starts = _point_starts(tracks, len(state.points))
    damping = 1e-3
    for scale in scales:
        cost = _cost(state, tracks, scale)
        for _ in range(steps):
            normal = _linearize(state, tracks, scale)
            gain = None  # stays so when no trial lowers the cost
            for _ in range(8):
                trial = _damped_step(normal, state, tracks, starts, damping)
                if trial is not None and trial.focal > 0:
                    trial_cost = _cost(trial, tracks, scale)
                    if trial_cost < cost:
                        gain = float((cost - trial_cost) / cost)
                        state, cost = trial, trial_cost
                        damping = max(damping / 5, 1e-9)
                        break
                damping *= 5
            if gain is None or (gain < tolerance and damping <= 1e-6):
                break
    return state, tracks
