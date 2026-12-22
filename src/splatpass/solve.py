"""Camera of one continuous shot, solved from feature tracks on their device."""

import logging
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace

import torch
from torch import Tensor

from splatpass.bundle import DTYPE, State, adjust, sum_by
from splatpass.scene import Cameras, Tracks

log = logging.getLogger(__name__)

# Pixel thresholds are for a 1080p picture and scale with the short side of the shot.
MIN_PARALLAX_PX = 2.0
"""Least motion a turn of the camera cannot explain. Feature noise alone stays below 1."""
MAX_ERROR_PX = 2.0
"""Largest median reprojection error of a solve that can be used."""
FOCAL_GUESSES = (0.7, 1.4, 2.8)
"""First guesses of the focal length, in picture widths: wide, normal and long lens."""
SCREEN_POINTS = 500
FINALISTS = 3
"""First guesses that are solved in full after all were screened on few points."""
LENS_STEP = 1.15
"""Ratio between the focal lengths that are tried around the one found."""
LENS_TOLERANCE = 0.02
"""A lens explains the shot about as well as the one found while the median error grows by less
than this share."""
WIDE_LENS_RANGE = 0.1
"""The user is warned when the lenses that explain the shot span more than this share."""
MAX_FOCAL = 4.0
"""Longest measured lens, in picture widths.

The range of lenses is read around the solution, so it cannot see a false one far from the truth.
Lenses of 8 picture widths gave such solutions.
"""
MIN_NOISE_PX = 0.1
"""No feature is placed better than this; on a very clean fit, errors are compared with it."""
SCENE_RADIUS = 30.0
"""Median distance from the cameras to the points, in world units, after the solve.

The training of the splats is set for this size. The export applies one scale and shift to the
positions, depth and camera together, so that the scene spans about 0 to 1.
"""


class NoParallaxError(ValueError):
    """The camera does not travel, so the shot holds no depth."""


def _rays(xy: Tensor, focal: float | Tensor) -> Tensor:
    ray = torch.cat([xy / focal, torch.ones_like(xy[..., :1])], -1)
    return ray / ray.norm(dim=-1, keepdim=True)


def _table(tracks: Tracks, frames: int) -> Tensor:
    """Row of the sighting of every point in every frame, or -1."""
    device = tracks.xy.device
    table = torch.full((frames, int(tracks.point.max()) + 1), -1, device=device)
    table[tracks.frame, tracks.point] = torch.arange(len(tracks.xy), device=device)
    return table


def _shared_rows(table: Tensor, first: int, second: int) -> tuple[Tensor, Tensor]:
    """Rows of the points seen in both frames."""
    before, after = table[first], table[second]
    both = (before >= 0) & (after >= 0)
    return before[both], after[both]


def _scalar(value: float, device: torch.device) -> Tensor:
    return torch.tensor(value, device=device, dtype=DTYPE)


def _fit_rotation(a: Tensor, b: Tensor) -> Tensor:
    """Rotation that best turns the rays `a` into the rays `b`, ignoring the worst ones.

    Args:
        a: Rays, ... x rows x 3. Leading dimensions are fitted on their own.
        b: Rays of the same shape.
    """
    weight = torch.ones_like(a[..., :1])
    for _ in range(5):
        u, _, vt = torch.linalg.svd(b.mT @ (a * weight))
        sign = torch.ones_like(u[..., 0])
        sign[..., 2] = torch.det(u @ vt)
        turn = (u * sign[..., None, :]) @ vt
        error = (a @ turn.mT - b).norm(dim=-1, keepdim=True)
        weight = 1 / (1 + (error / error.median(-2, keepdim=True).values.clamp_min(1e-9)) ** 2)
    return turn


def parallax(tracks: Tracks, frames: int, width: int, height: int) -> float:
    """Motion of the picture that no turn of the camera explains, in pixels at 1080p.

    Pairs of frames from neighbours to far apart are fitted with a pure rotation, for the lens that
    suits a turning camera best. What is left of the widest pairs comes from travel.

    Args:
        tracks: Pixels counted from the image centre.
        frames: Number of frames of the shot.
        width: Width of the picture.
        height: Height of the picture.

    Raises:
        ValueError: No two frames share enough features.
    """
    # Many small operations: faster on the CPU than on a GPU.
    tracks = Tracks(tracks.frame.cpu(), tracks.point.cpu(), tracks.xy.cpu())
    table = _table(tracks, frames)
    gaps = sorted({2**power for power in range(frames.bit_length())} | {frames - 1})
    pairs: list[list[tuple[Tensor, Tensor]]] = []
    for gap in (gap for gap in gaps if 0 < gap < frames):
        found = []
        starts = torch.linspace(0, frames - 1 - gap, min(8, frames - gap)).round().long()
        for first in starts.unique().tolist():
            a, b = _shared_rows(table, first, first + gap)
            if len(a) >= 30:
                stride = math.ceil(len(a) / 500)
                found.append((tracks.xy[a[::stride]], tracks.xy[b[::stride]]))
        if found:
            pairs.append(found)
    if not pairs:
        raise ValueError("too few features are shared between frames to solve the camera")

    def unexplained(focals: Tensor) -> Tensor:
        """Pixels left by the widest pairs, for each focal length."""
        worst = torch.zeros_like(focals)
        for found in pairs:
            errors = []
            for before, after in found:
                a, b = (
                    _rays(xy.expand(len(focals), -1, -1), focals[:, None, None])
                    for xy in (before, after)
                )
                errors.append((a @ _fit_rotation(a, b).mT - b).norm(dim=-1).median(-1).values)
            worst = torch.maximum(worst, torch.stack(errors).median(0).values * focals)
        return worst

    low, high = math.log(0.3 * width), math.log(8 * width)
    best = math.inf
    for _ in range(2):  # A coarse search of the lens, then a fine one around the best.
        logs = torch.linspace(low, high, 25, dtype=DTYPE)
        values = unexplained(logs.exp())
        middle = int(values.argmin())
        best = min(best, float(values[middle]))
        step = (high - low) / 24
        low, high = float(logs[middle]) - step, float(logs[middle]) + step
    return best * 1080 / min(width, height)


def _chain_rotations(tracks: Tracks, frames: int, focal: Tensor) -> tuple[Tensor, Tensor]:
    """First guess: the camera only turns. Returns rotations and point directions."""
    ray = _rays(tracks.xy, focal)
    table = _table(tracks, frames)
    rotations = [torch.eye(3, device=ray.device, dtype=DTYPE)]
    for frame in range(1, frames):
        a, b = _shared_rows(table, frame - 1, frame)
        if len(a) < 8:
            raise ValueError(
                f"frames {frame} and {frame + 1} share too few features ({len(a)}, 8 needed): "
                "is there a cut?"
            )
        rotations.append(_fit_rotation(ray[a], ray[b]) @ rotations[-1])
    rotation = torch.stack(rotations)
    turned = (rotation[tracks.frame].mT @ ray[..., None])[..., 0]
    # A robust mean: a few wrong sightings must not drag the first direction of their point away.
    weight = torch.ones_like(turned[:, :1])
    for _ in range(4):
        direction = sum_by(tracks.point, turned * weight, table.shape[1])
        direction = direction / direction.norm(dim=-1, keepdim=True)
        miss = (turned - direction[tracks.point]).norm(dim=-1, keepdim=True)
        weight = 1 / (1 + (miss / miss.median().clamp_min(1e-9)) ** 2)
    return rotation, direction / direction.norm(dim=-1, keepdim=True)


def _solve_keyframes(
    tracks: Tracks, frames: int, width: int, keys: Tensor, unit: float, known: float | None
) -> tuple[State, Tensor]:
    """Solve a few frames from several guesses of the lens and of the travel.

    The six travel directions avoid the hollow/bump twin solution.

    Returns:
        The best solution of the keyframes, and the turning guess of all frames it started from.
    """
    device = keys.device
    number = torch.full((frames,), -1, device=device)
    number[keys] = torch.arange(len(keys), device=device)
    rows = number[tracks.frame] >= 0
    seen = torch.bincount(tracks.point[rows], minlength=int(tracks.point.max()) + 1)
    well_seen = (seen >= 4).nonzero()[:, 0]
    if len(well_seen) < 50:
        raise ValueError("too few features last through the shot to solve the camera")
    random = torch.Generator(device).manual_seed(0)
    order = torch.randperm(len(well_seen), device=device, generator=random)

    def select(points: Tensor) -> Tracks:
        part = tracks.select(rows & points[tracks.point], points)
        return replace(part, frame=number[part.frame])

    kept = torch.zeros(len(seen), dtype=torch.bool, device=device)
    kept[well_seen[order[:4000]]] = True
    part = select(kept)
    travel = torch.linspace(-0.1, 0.1, len(keys), device=device, dtype=DTYPE)
    lenses = [known] if known else [guess * width for guess in FOCAL_GUESSES]
    chains = {lens: _chain_rotations(tracks, frames, _scalar(lens, device)) for lens in lenses}

    def attempt(
        data: Tracks, chosen: Tensor, lens: float, axis: int, sign: int, rough: bool
    ) -> tuple[bool, float, State]:
        rotation, points = chains[lens]
        center = torch.zeros(len(keys), 3, device=device, dtype=DTYPE)
        center[:, axis] = sign * travel
        focal = _scalar(lens, device)
        guess = State(rotation[keys], center, focal, points[chosen], known is not None)
        scales = (50 * unit, 5 * unit) if rough else (50 * unit, 5 * unit, 2 * unit)
        state, fitted = adjust(guess, data, scales, 8 if rough else 25)
        error, depth = state.errors(fitted)
        in_front = float((depth > 0).double().mean()) > 0.98
        return in_front, float(torch.log1p((error / unit) ** 2).mean()), state

    # Every guess is tried on few points, and only the best ones are solved in full.
    few = torch.zeros_like(kept)
    few[well_seen[order[:SCREEN_POINTS]]] = True
    screen = select(few)
    tried = []
    for lens in lenses:
        for axis in range(3):
            for sign in (1, -1):
                in_front, cost, _ = attempt(screen, few, lens, axis, sign, rough=True)
                tried.append((not in_front, cost, lens, axis, sign))
                log.debug("lens %.0f, travel %d %+d: cost %.3f", lens, axis, sign, cost)
    best, best_cost = None, math.inf
    for _, _, lens, axis, sign in sorted(tried)[:FINALISTS]:
        in_front, cost, state = attempt(part, kept, lens, axis, sign, rough=False)
        if in_front and cost < best_cost:
            best, best_cost = (state, chains[lens][0]), cost
    if best is None:
        raise ValueError("the camera solve failed: no solution keeps the scene in front")
    return best


def _spread(keyframes: State, rotation: Tensor, keys: Tensor) -> tuple[Tensor, Tensor]:
    """Extend the solved keyframes to all frames, along the first rotation guess."""
    frames = torch.arange(len(rotation), device=keys.device)
    after = torch.searchsorted(keys, frames).clamp(1, len(keys) - 1)
    a, b = keys[after - 1], keys[after]
    mix = ((frames - a) / (b - a)).to(DTYPE)[:, None]
    center = keyframes.center[after - 1] * (1 - mix) + keyframes.center[after] * mix
    from_a = keyframes.rotation[after - 1] @ rotation[a].mT @ rotation
    from_b = keyframes.rotation[after] @ rotation[b].mT @ rotation
    u, _, vt = torch.linalg.svd(from_a * (1 - mix[..., None]) + from_b * mix[..., None])
    return u @ vt, center


def _triangulate(
    rotation: Tensor, center: Tensor, focal: Tensor, tracks: Tracks, unit: float
) -> Tensor:
    """Points closest to the rays of their sightings, giving less weight to rays that miss."""
    ray = (rotation[tracks.frame].mT @ _rays(tracks.xy, focal)[..., None])[..., 0]
    identity = torch.eye(3, device=ray.device, dtype=DTYPE)
    across = identity - ray[..., None] * ray[:, None]
    count = int(tracks.point.max()) + 1
    weight = torch.ones_like(ray[:, :1])
    for _ in range(5):
        weighted = across * weight[..., None]
        matrix = sum_by(tracks.point, weighted, count) + 1e-9 * identity
        target = sum_by(tracks.point, weighted @ center[tracks.frame][..., None], count)
        points = torch.linalg.solve(matrix, target)[..., 0]
        offset = points[tracks.point] - center[tracks.frame]
        miss = (across @ offset[..., None])[..., 0].norm(dim=-1, keepdim=True)
        angle = miss / offset.norm(dim=-1, keepdim=True).clamp_min(1e-12) * focal
        weight = 1 / (1 + (angle / (5 * unit)) ** 2)  # a sound first guess is about that close
    return points


def _reconstruct(
    tracks: Tracks, frames: int, width: int, unit: float, known: float | None = None
) -> tuple[State, Tracks]:
    """Solve lens, camera path and points from pixels counted from the image centre."""
    keys = torch.linspace(0, frames - 1, min(frames, 24), device=tracks.xy.device)
    keys = keys.round().long().unique()
    keyframes, rotation = _solve_keyframes(tracks, frames, width, keys, unit, known)
    rotation, center = _spread(keyframes, rotation, keys)
    points = _triangulate(rotation, center, keyframes.focal, tracks, unit)
    state = replace(keyframes, rotation=rotation, center=center, points=points)

    _, depth = state.errors(tracks)
    nearest = torch.full((len(points),), math.inf, device=depth.device, dtype=DTYPE)
    nearest = nearest.scatter_reduce(0, tracks.point, depth, "amin")
    keep = nearest > 0.05 * depth.median()
    tracks = tracks.select(keep[tracks.point], keep)
    state, tracks = adjust(replace(state, points=points[keep]), tracks, (5 * unit, unit), 30)

    # Drop the wrong sightings first: one of them must not condemn the whole of a long track.
    error, _ = state.errors(tracks)
    good = error < 4 * unit
    count = torch.bincount(tracks.point[good], minlength=len(state.points))
    total = sum_by(tracks.point[good], error[good], len(state.points))
    keep = (count >= 2) & (total / count.clamp_min(1) < 2 * unit)
    tracks = tracks.select(good & keep[tracks.point], keep)
    return adjust(replace(state, points=state.points[keep]), tracks, (unit,), 300, tolerance=1e-9)


def level_axes(rotation: Tensor, pitch: float | None) -> Tensor:
    """World axes from the camera poses: X right, Y away, Z up. The camera is taken not to roll.

    A camera that pans shows by itself which way is up. Otherwise up is that of the camera,
    corrected by `pitch`.

    Args:
        rotation: World to camera rotations, frames x 3 x 3.
        pitch: How much the camera looks down, in degrees, or None if unknown.

    Returns:
        The three axes as rows.
    """
    right, up, away = rotation[:, 0], -rotation[:, 1].mean(0), rotation[:, 2].mean(0)
    spread, vectors = torch.linalg.eigh(right.T @ right / len(right))
    if pitch is None and spread[1] > 0.05:  # The pan is wide enough, about 20 degrees each way.
        axis = vectors[:, 0]
        up = axis * torch.sign(axis @ up)
        x = rotation[len(rotation) // 2, 0]
    else:
        if pitch is None:
            log.warning(
                "the camera does not pan enough to show which way is up: it is taken as looking "
                "at the horizon. If it looks down or up, give `pitch`, in degrees down"
            )
        x = right.mean(0)
        angle = math.radians(pitch or 0.0)
        up = math.cos(angle) * up - math.sin(angle) * away
    up = up / up.norm()
    x = x - (x @ up) * up
    x = x / x.norm()
    return torch.stack([x, torch.linalg.cross(up, x), up])


def _view_angle(focal: float, width: int) -> float:
    """Horizontal angle of view in degrees."""
    return math.degrees(2 * math.atan(width / (2 * focal)))


def _lens_advice(found: float, width: int) -> str:
    """What was found and how to choose the lens, for someone who does not know it."""
    usual = width / (2 * math.tan(math.radians(60 / 2)))
    return (
        f"Found: {found:.0f} px, a horizontal angle of view of {_view_angle(found, width):.0f} "
        f"degrees. To choose the lens, run again with its focal length in pixels, "
        f"width / (2 tan(angle / 2)): {usual:.0f} for 60 degrees on this picture"
    )


def _lens_range(state: State, tracks: Tracks, unit: float) -> tuple[float, float]:
    """Shortest and longest focal lengths that explain the tracks about as well as the one found.

    Errors of real tracks go together, so the shape of the fit around the solution says far too
    little. The shot is solved again with the lens held further and further on each side.
    """
    found = float(state.focal)
    best = float(state.errors(tracks)[0].median())
    limits = []
    for step in (1 / LENS_STEP, LENS_STEP):
        held, reach = replace(state, focal_held=True), 0.0
        for number in range(1, 5):
            held, _ = adjust(replace(held, focal=held.focal * step), tracks, (unit,), 100)
            error = float(held.errors(tracks)[0].median())
            rise = (error - best) / max(best, MIN_NOISE_PX * unit)
            if rise > LENS_TOLERANCE:
                # The rise grows as the square of the distance: where it crossed the tolerance.
                reach = max(reach, number * math.sqrt(LENS_TOLERANCE / rise))
                break
            reach = number
        limits.append(found * step**reach)
    return limits[0], limits[1]


@contextmanager
def _repeatable() -> Iterator[None]:
    """Make the same tracks give the same camera on every run.

    A GPU adds up the normal equations in any order. Where the fit barely tells the lens, that
    rounding is enough to move it.
    """
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        # A few operations have no repeatable form. PyTorch warns at each of their calls, though
        # their results here do not change from run to run.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"(?s).*[Dd]eterministic.*")
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@_repeatable()
def solve(
    tracks: Tracks,
    frames: int,
    width: int,
    height: int,
    pitch: float | None = None,
    focal: float | None = None,
) -> tuple[Cameras, Tensor, Tracks]:
    """Solve lens, camera path and points of a shot, in level world axes.

    Args:
        tracks: Every point is seen in at least two frames.
        frames: Number of frames of the shot.
        width: Width of the picture.
        height: Height of the picture.
        pitch: How much the camera looks down, in degrees, when the shot does not show it.
        focal: Focal length in pixels, when it is known. It is then held, not measured.

    Returns:
        Cameras, points, and the sightings of these points.

    Raises:
        NoParallaxError: The camera does not travel.
        ValueError: The shot cannot be solved; the message says why.
    """
    unit = min(width, height) / 1080
    half = torch.tensor([width / 2, height / 2]).to(tracks.xy)
    centred = replace(tracks, xy=tracks.xy.to(DTYPE) - half)
    travel = parallax(centred, frames, width, height)
    if travel < MIN_PARALLAX_PX:
        raise NoParallaxError(
            f"the camera does not travel enough to see depth: {travel:.2f} px of parallax at "
            f"1080p, {MIN_PARALLAX_PX} needed"
        )
    state, fitted = _reconstruct(centred, frames, width, unit, focal)
    error, _ = state.errors(fitted)
    median = float(error.median()) / unit
    log.info(
        "camera: %d points, median error %.2f px at 1080p, focal %.0f px, parallax %.1f px",
        *(len(state.points), median, float(state.focal), travel),
    )
    if median > MAX_ERROR_PX:
        raise ValueError(
            f"the camera solve failed: median error {median:.1f} px at 1080p. "
            "One shot without cut, filmed with one fixed lens, is needed"
        )
    if focal is None:
        found = float(state.focal)
        if found > MAX_FOCAL * width:
            raise ValueError(
                f"the camera solve cannot be trusted: the lens found is longer than "
                f"{MAX_FOCAL:g} picture widths. {_lens_advice(found, width)}"
            )
        low, high = _lens_range(state, fitted, unit)
        log.info("lenses that explain the shot: %.0f to %.0f px", low, high)
        if high / low > 1 + WIDE_LENS_RANGE:
            log.warning(
                "the shot tells the focal length poorly: %.0f to %.0f px explain it about as well, "
                "a horizontal angle of view of %.0f to %.0f degrees. A camera that travels "
                "without turning does that. %s",
                *(low, high, _view_angle(high, width), _view_angle(low, width)),
                _lens_advice(found, width),
            )
    axes = level_axes(state.rotation, pitch)
    middle = state.points.median(0).values
    scale = SCENE_RADIUS / (state.points - state.center.mean(0)).norm(dim=-1).median()
    cameras = Cameras(
        width,
        height,
        float(state.focal),
        rotation=state.rotation @ axes.T,
        center=(state.center - middle) @ axes.T * scale,
    )
    points = (state.points - middle) @ axes.T * scale
    return cameras, points, replace(fitted, xy=fitted.xy + half)
