import logging
import math
import re

import pytest
import torch
from torch import Tensor

from sightings import FOCAL, HEIGHT, WIDTH, ground_points, see
from splatpass.bundle import rotation_from_vector
from splatpass.scene import Tracks
from splatpass.solve import NoParallaxError, level_axes, solve

FRAMES, PITCH = 12, 45.0
POINTS = 400


def _camera(yaw: Tensor, position: Tensor) -> tuple[Tensor, Tensor]:
    """Poses that look `PITCH` degrees down, turned by `yaw` radians from the Y axis."""
    cos, sin = math.cos(math.radians(PITCH)), math.sin(math.radians(PITCH))
    zero = torch.zeros_like(yaw)
    right = torch.stack([yaw.cos(), -yaw.sin(), zero], -1)
    forward = torch.stack([yaw.sin() * cos, yaw.cos() * cos, zero - sin], -1)
    down = torch.linalg.cross(forward, right)
    return torch.stack([right, down, forward], 1), position


def _path(pan: float, travel: float) -> tuple[Tensor, Tensor]:
    """A camera that pans `pan` degrees each way while it travels `travel` to each side."""
    time = torch.linspace(-1, 1, FRAMES, dtype=torch.float64)
    height = math.tan(math.radians(PITCH)) * 4
    position = torch.stack([travel * time, -4 + 0.3 * travel * time, height + 0 * time], -1)
    return _camera(math.radians(pan) * time, position)


def _shot(pan: float, travel: float) -> tuple[Tensor, Tensor, Tracks]:
    rotation, center = _path(pan, travel)
    tracks, _ = see(rotation, center, ground_points(POINTS), noise=0.5, wrong=0.05)
    return rotation, center, tracks


def _path_error(solved: Tensor, true: Tensor) -> float:
    """Largest distance left after the best turn, scale and shift, over the length of the path."""
    a, b = solved - solved.mean(0), true - true.mean(0)
    u, values, vt = torch.linalg.svd(b.T @ a)
    scale = values.sum() / (a**2).sum()
    error = (a @ (u @ vt).T * scale - b).norm(dim=-1).max()
    return float(error / (true[-1] - true[0]).norm())


def _up_error(solved: Tensor, true: Tensor) -> float:
    """Degrees between the world Z seen by the cameras and where it really is."""
    cosine = torch.cosine_similarity(solved[:, :, 2], true[:, :, 2]).clamp(-1, 1)
    return float(torch.rad2deg(torch.arccos(cosine)).max())


def test_noisy_tracks_give_the_camera_and_the_up_axis(caplog: pytest.LogCaptureFixture) -> None:
    rotation, center, tracks = _shot(pan=30, travel=1.2)
    cameras, points, fitted = solve(tracks, FRAMES, WIDTH, HEIGHT)
    assert abs(cameras.focal / FOCAL - 1) < 0.01
    assert _path_error(cameras.center, center) < 0.01
    assert _up_error(cameras.rotation, rotation) < 1
    assert "tells the focal length poorly" not in caplog.text
    pixel, _ = cameras.project(0, points[fitted.point[fitted.frame == 0]])
    assert (pixel - fitted.xy[fitted.frame == 0]).norm(dim=-1).median() < 1


@pytest.mark.parametrize(
    ("pan", "pitch", "error"),
    [
        (30, None, 0),  # the pan shows where up is
        (30, PITCH, 0),
        (0, PITCH, 0),
        (0, None, PITCH),  # the camera is then taken as looking at the horizon
    ],
)
def test_world_z_of_a_camera_that_looks_down(
    pan: float, pitch: float | None, error: float, caplog: pytest.LogCaptureFixture
) -> None:
    rotation, _ = _path(pan, travel=1.2)
    # A solve gives the poses in any axes; `level_axes` has to find the level ones again.
    turn = rotation_from_vector(torch.tensor([[0.4, -1.1, 2.0]], dtype=torch.float64))[0]
    axes = level_axes(rotation @ turn, pitch)
    assert _up_error(rotation @ turn @ axes.T, rotation) == pytest.approx(error, abs=0.1)
    assert ("give `pitch`" in caplog.text) == (error > 0)


@pytest.mark.parametrize("noise", [0.2, 1.0])
def test_a_camera_that_only_turns_is_refused(noise: float) -> None:
    rotation, center = _path(pan=20, travel=0)
    tracks, _ = see(rotation, center, ground_points(POINTS), noise=noise, wrong=0.05)
    with pytest.raises(NoParallaxError, match="px of parallax"):
        solve(tracks, FRAMES, WIDTH, HEIGHT)


@pytest.mark.gpu
def test_the_solve_runs_on_the_gpu() -> None:
    rotation, center, tracks = _shot(pan=30, travel=1.2)
    moved = Tracks(tracks.frame.cuda(), tracks.point.cuda(), tracks.xy.cuda())
    cameras, points, _ = solve(moved, FRAMES, WIDTH, HEIGHT)
    assert points.device.type == "cuda"
    assert abs(cameras.focal / FOCAL - 1) < 0.01
    assert _path_error(cameras.center.cpu(), center) < 0.01
    assert _up_error(cameras.rotation.cpu(), rotation) < 1
    again = solve(moved, FRAMES, WIDTH, HEIGHT)[0]
    assert again.focal == cameras.focal
    assert torch.equal(again.center, cameras.center)


def _lens_range(log: str) -> tuple[float, float]:
    found = re.search(r"lenses that explain the shot: (\d+) to (\d+) px", log)
    assert found
    return float(found[1]), float(found[2])


def test_drifting_tracks_leave_the_true_lens_in_the_range(caplog: pytest.LogCaptureFixture) -> None:
    # Each track slides its own way, so its errors go together: the fit looks far surer of the lens
    # than it is. Here it is 18 % off.
    caplog.set_level(logging.INFO)
    rotation, center = _path(pan=6, travel=1.2)
    tracks, _ = see(rotation, center, ground_points(POINTS), noise=0.3, wrong=0.02)
    count = int(tracks.point.max()) + 1
    random = torch.Generator().manual_seed(2)
    way = torch.randn(count, 2, dtype=torch.float64, generator=random)
    slide = 8 * way[tracks.point] * (tracks.frame / FRAMES - 0.5)[:, None]
    solve(Tracks(tracks.frame, tracks.point, tracks.xy + slide), FRAMES, WIDTH, HEIGHT, PITCH)
    low, high = _lens_range(caplog.text)
    assert low < FOCAL < high
    assert "tells the focal length poorly" in caplog.text


def test_without_a_turn_the_lens_is_poorly_told(caplog: pytest.LogCaptureFixture) -> None:
    rotation, center = _path(pan=0, travel=1.2)
    points = ground_points(POINTS)
    tracks, seen = see(rotation, center, points, noise=0.5, wrong=0.05)
    caplog.set_level(logging.INFO)
    solve(tracks, FRAMES, WIDTH, HEIGHT, PITCH)
    low, high = _lens_range(caplog.text)
    assert low < FOCAL < high
    assert re.search(r"poorly.*angle of view of \d+ degrees.*1663 for 60", caplog.text)
    cameras, solved, _ = solve(tracks, FRAMES, WIDTH, HEIGHT, PITCH, focal=FOCAL)
    assert cameras.focal == FOCAL
    assert _path_error(cameras.center, center) < 0.01
    # Depth over travel is free of the unknown scale of the world: compare it with the truth.
    ratio = []
    for position, distance in ((center, seen), (cameras.center, solved)):
        length = (position[-1] - position[0]).norm()
        ratio.append((distance - position[0]).norm(dim=-1).median() / length)
    assert float(ratio[1] / ratio[0]) == pytest.approx(1, abs=0.02)


def test_a_very_long_lens_is_not_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, tracks = _shot(pan=30, travel=1.2)
    monkeypatch.setattr("splatpass.solve.MAX_FOCAL", 0.5)
    with pytest.raises(ValueError, match="picture widths"):
        solve(tracks, FRAMES, WIDTH, HEIGHT)


def test_long_tracks_with_many_wrong_matches_still_give_the_camera() -> None:
    rotation, center = _path(pan=30, travel=1.2)
    tracks, _ = see(rotation, center, ground_points(800), noise=0.5, wrong=0.2)
    cameras, _, fitted = solve(tracks, FRAMES, WIDTH, HEIGHT)
    assert abs(cameras.focal / FOCAL - 1) < 0.01
    assert _path_error(cameras.center, center) < 0.01
    # Only the wrong sightings are left out, not every track that holds one.
    assert len(fitted.xy) > 0.45 * len(tracks.xy)


def test_a_cut_is_refused() -> None:
    _, _, tracks = _shot(pan=0, travel=1.2)
    second = tracks.frame >= FRAMES // 2
    point = tracks.point + second * (int(tracks.point.max()) + 1)
    _, point = point.unique(return_inverse=True)
    with pytest.raises(ValueError, match="cut"):
        solve(Tracks(tracks.frame, point, tracks.xy), FRAMES, WIDTH, HEIGHT)
