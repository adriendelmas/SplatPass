import numpy as np
import pytest
import torch

from splatpass import motion, render, train
from splatpass.scene import Cameras
from synthetic import make_shot

SCALE = 7.5


def _noise(shift: float) -> torch.Tensor:
    """Smooth random texture, moved to the right by `shift` pixels."""
    random = np.random.default_rng(0)
    waves = random.uniform(-0.4, 0.4, (40, 3))
    y, x = np.mgrid[:96, :128].astype(np.float32)
    image = sum(np.sin(a * (x - shift) + b * y + 9 * c) for a, b, c in waves)
    return torch.from_numpy((0.5 + image / 20).astype(np.float32))


def test_flow_measures_a_shift() -> None:
    flow = motion._flow(_noise(0), _noise(1.5))[:, 16:-16, 16:-16]
    assert flow[0].median() == pytest.approx(1.5, abs=0.1)
    assert flow[1].median() == pytest.approx(0, abs=0.1)


def test_two_equal_pictures_have_no_flow() -> None:
    assert motion._flow(_noise(0), _noise(0)).abs().max() < 1e-4


def test_a_slow_area_counts_only_where_it_touches_a_fast_one() -> None:
    y, x = torch.meshgrid(torch.arange(100), torch.arange(200), indexing="ij")
    disk = (x - 50) ** 2 + (y - 50) ** 2
    fast = disk < 22**2
    fast[80:82, 150:152] = True  # a few pixels of noise, in a slow area of its own
    slow = fast | (disk < 30**2)
    slow[10:30, 150:180] = True
    fast[10:14, 150:180] = True  # enough fast pixels, but too small a share of their area
    slow[70:90, 140:170] = True
    # A long thin arm of the plume, that winds: joined all the same.
    slow[5, 40:120] = slow[5:25, 40] = True
    area = motion._joined_to_fast(slow, fast, 50)
    assert torch.equal(area[:, :130], slow[:, :130])
    assert not area[:, 130:].any()


def _find(still: bool) -> tuple[float, float]:
    """Share of the moving pixels that are marked, and share of the still pixels."""
    shot = make_shot(width=640, height=360, frames=24, device="cuda", still=still)
    images = [(image * 65535).round().cpu().numpy().astype(np.uint16) for image in shot.images]
    cameras = Cameras(640, 360, shot.focal, shot.rotation, shot.center * SCALE)
    seen = shot.positions.reshape(-1, 3).cpu() * SCALE
    random = torch.Generator().manual_seed(0)
    points = seen[torch.randperm(len(seen), generator=random)[:4000]].cuda()
    splats = train.train(images, cameras, points, steps=2000)
    moving = motion.find_moving(images, cameras, splats)
    frame = 12
    flags = moving.float()[:, None].repeat(1, 3)
    marked = render.draw(splats, cameras, frame, flags)[0][..., 0] > 0.5
    truth = shot.moving[frame]
    ground = shot.positions[frame]
    # The rim of the moving disk is left out: splats straddle it.
    distance = (ground[..., :2] - ground.new_tensor([0.3, 0.2])).norm(dim=-1)
    inner, outer = truth & (distance < 0.55), ~truth & (distance > 1.15)
    found = float(marked[inner].float().mean()) if not still else 0.0
    wrong = float(marked[outer if not still else ~truth].float().mean())
    print(f"found {found:.4f}, wrong {wrong:.4f}")
    return found, wrong


@pytest.mark.gpu
def test_what_slides_on_a_still_scene_is_marked() -> None:
    found, wrong = _find(still=False)
    assert found > 0.9
    # Some still pixels are marked: the floor is low, so that slow dust is not missed.
    assert wrong < 0.07


@pytest.mark.gpu
def test_little_is_marked_when_nothing_moves() -> None:
    _, wrong = _find(still=True)
    assert wrong < 0.05
