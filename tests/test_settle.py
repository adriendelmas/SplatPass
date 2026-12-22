import numpy as np
import pytest
import torch

from splatpass import motion, render, settle, train
from splatpass.scene import Cameras, Splats
from synthetic import make_shot

SCALE = 7.5


def test_a_flat_slope_is_carried_across_a_hole() -> None:
    y, x = torch.meshgrid(torch.arange(96.0), torch.arange(128.0), indexing="ij")
    slope = 1 + 0.002 * x + 0.004 * y
    known = torch.ones_like(slope, dtype=torch.bool)
    known[30:70, 40:100] = False
    filled = settle._fill(torch.where(known, slope, 0.0), known)
    assert torch.equal(filled[known], slope[known])
    assert (filled / slope - 1).abs().max() < 0.01


def test_a_near_ridge_is_not_carried_behind_it() -> None:
    y, _ = torch.meshgrid(torch.arange(200.0), torch.arange(300.0), indexing="ij")
    # Behind the ridge nothing is below the hole: the ground's slope is not extrapolated.
    ground = 0.1 + 0.0002 * y
    ridge = y > 130
    nearness = torch.where(ridge, 0.5 + 0.001 * y, ground)
    known = torch.ones_like(ridge)
    known[60:136, 90:210] = False
    front = settle._in_front(torch.where(known, nearness, 0.0), known)
    assert not front[~ridge].any()
    filled = settle._fill(torch.where(known, nearness, 0.0), known & ~front)
    assert (filled[60:130, 90:210] / ground[60:130, 90:210] - 1).abs().max() < 0.06


def test_a_slanted_ground_has_nothing_in_front() -> None:
    y, _ = torch.meshgrid(torch.arange(200.0), torch.arange(300.0), indexing="ij")
    known = torch.ones_like(y, dtype=torch.bool)
    known[60:136, 90:210] = False
    assert not settle._in_front(torch.where(known, 0.02 + 0.002 * y, 0.0), known).any()


def test_the_band_vanishes_at_the_rim() -> None:
    known = torch.ones(200, 300, dtype=torch.bool)
    known[40:160, 60:240] = False
    known[180:184, 10:14] = False
    inside = settle._inside(known)
    assert inside[100, 60] < 0.2
    assert inside[100, 150] == 1
    assert inside[180:184, 10:14].max() == 0


def test_nothing_is_done_when_nothing_moves() -> None:
    one = torch.ones(2, 3)
    splats = Splats(one, torch.ones(2, 4), one, one[:, 0], one)
    cameras = Cameras(8, 8, 8.0, torch.eye(3)[None], torch.zeros(1, 3))
    assert settle.settle([], cameras, splats, torch.zeros(2, dtype=torch.bool)) is splats


@pytest.mark.gpu
def test_lumps_are_laid_back_on_the_scene() -> None:
    shot = make_shot(width=480, height=270, frames=24, device="cuda")
    images = [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]
    cameras = Cameras(480, 270, shot.focal, shot.rotation, shot.center * SCALE)
    seen = shot.positions.reshape(-1, 3).cpu() * SCALE
    random = torch.Generator().manual_seed(0)
    points = seen[torch.randperm(len(seen), generator=random)[:4000]].cuda()
    splats = train.train(images, cameras, points, steps=2000)
    moving, beside = motion.find_moving(images, cameras, splats)
    # Make lumps, as dust does: pull what moves a fifth of the way towards the middle camera.
    eye = cameras.center[12].to(splats.means)
    lumps = torch.where(moving[:, None], eye + (splats.means - eye) * 0.8, splats.means)
    trained = splats
    splats = Splats(lumps, splats.quats, splats.scales, splats.opacities, splats.colors)
    # Part of the lumps is not reported, as when dust is too slow to be seen moving.
    missed = moving & (torch.rand(len(splats), device="cuda") < 0.2)
    found = ~(moving & ~missed) & settle._floating(cameras, splats, moving & ~missed, 9)
    caught, others = int((found & missed).sum()), int((found & ~moving).sum())
    print(f"stragglers: {caught} of {int(missed.sum())} missed, {others} others")
    assert (found & missed).sum() > 0.8 * missed.sum()
    # The training is not the same from run to run on a GPU: 35 to 170 of 7000 have been seen.
    assert (found & ~moving).sum() < 0.05 * len(splats)
    settled = settle.settle(images, cameras, splats, moving & ~missed, beside, steps=1000)

    frame = 8
    local = (shot.positions[frame] * SCALE - cameras.center[frame]) @ cameras.rotation[frame].T
    ground = shot.positions[frame]
    distance = (ground[..., :2] - ground.new_tensor([0.3, 0.2])).norm(dim=-1)
    under, away = distance < 0.7, distance > 1.3
    rim = (distance > 0.75) & (distance < 1.0)

    def depth_error(cloud: Splats) -> tuple[float, float, torch.Tensor]:
        depth = render.draw(cloud, cameras, frame)[1]
        error = (depth / local[..., 2] - 1).abs()
        return float(error[under].median()), float(error[away].median()), depth

    _, _, original = depth_error(trained)
    before_under, before_away, _ = depth_error(splats)
    after_under, after_away, after = depth_error(settled)
    print(
        f"under {before_under:.4f} -> {after_under:.4f}, away {before_away:.4f} -> {after_away:.4f}"
    )
    assert before_under > 0.1
    # Nothing is seen under the disk: the depth is carried across a ground that waves by several
    # percent, so it cannot come back exactly.
    assert after_under < 0.06
    assert after_away < before_away * 1.1
    # Away from the disk, a pixel that no marked splat covers keeps the depth of the training. Some
    # still splats are marked by the low motion floor: the pixels they cover in part do change.
    share = render.draw(trained, cameras, frame, moving.float()[:, None])[0][..., 0]
    change = (after / original - 1).abs()
    unchanged = float((change[away & (share < 0.01)] < 0.01).float().mean())
    # A step at the rim of the moving area would show there as a change of depth.
    step = float(change[rim].median())
    print(f"unchanged away {unchanged:.4f}, rim median {step:.4f}")
    assert unchanged > 0.98
    assert step < 0.015
