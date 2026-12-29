"""The three shapes: a galaxy, an eye, and a word. Coordinates are in page units, y points down."""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILT = 0.40  # Vertical squash of the disc, seen at an angle.
LEAN = np.radians(-9)  # Rotation of the tilted disc on the page.

IRIS = np.array([0.0, -0.035])
IRIS_RADIUS, PUPIL_RADIUS = 0.355, 0.125
EYE_WIDTH = 0.90  # Half the distance between the corners.
TAIL = 0.17  # How fast an arm levels out after it passes a corner.


def disc_to_page(disc: np.ndarray) -> np.ndarray:
    x, y = disc[..., 0], disc[..., 1] * TILT
    c, s = np.cos(LEAN), np.sin(LEAN)
    return np.stack([c * x - s * y, s * x + c * y], -1)


def page_to_disc(page: np.ndarray) -> np.ndarray:
    c, s = np.cos(LEAN), np.sin(LEAN)
    return np.stack([c * page[..., 0] + s * page[..., 1], (-s * page[..., 0] + c * page[..., 1]) / TILT], -1)


def sample_galaxy(n: int, rng: np.random.Generator) -> np.ndarray:
    """Points in the plane of the disc: a bulge, two strong arms, two weak arms, and a thin disc."""
    kind = rng.choice(3, n, p=[0.17, 0.68, 0.15])
    arm_angle = rng.choice([0, np.pi, np.pi / 2, 3 * np.pi / 2], n, p=[0.36, 0.36, 0.14, 0.14])
    r_arm = 0.13 + rng.gamma(2.3, 0.17, n)
    spread = rng.normal(0, 0.17, n) * rng.uniform(0.5, 1, n)
    theta_arm = arm_angle + np.log(r_arm / 0.13) / np.tan(np.radians(19)) + spread

    r = np.where(kind == 0, np.abs(rng.normal(0, 0.085, n)), np.where(kind == 1, r_arm, rng.gamma(2, 0.2, n)))
    theta = np.where(kind == 1, theta_arm, rng.uniform(0, 2 * np.pi, n))
    points = np.stack([r * np.cos(theta), r * np.sin(theta)], -1)[r < 1.12]
    if len(points) < n:
        points = np.concatenate([points, sample_galaxy(n - len(points), rng)])
    return points


def word_sampler(word: str, font_path: str, weight: int, width: float, tracking: float):
    """Return a function that draws uniform points from the inside of the letters."""
    font = ImageFont.truetype(font_path, 400)
    font.set_variation_by_axes([weight])
    starts = np.cumsum([0] + [font.getlength(letter) + tracking * 400 for letter in word])
    sheet = Image.new("L", (int(starts[-1]) + 200, 700))
    for letter, x in zip(word, starts):
        ImageDraw.Draw(sheet).text((100 + x, 100), letter, font=font, fill=255)
    image = sheet.crop(sheet.getbbox())
    rows, cols = np.nonzero(np.array(image) > 127)
    scale = width / image.width

    def sample(n: int, rng: np.random.Generator) -> np.ndarray:
        i = rng.integers(len(rows), size=n)
        xy = np.stack([cols[i], rows[i]], -1) + rng.random((n, 2))
        return (xy - [image.width / 2, image.height / 2]) * scale

    return sample


def lid(x: np.ndarray, height: float, power: float) -> np.ndarray:
    """A lid between the corners. Past the corners it runs on as the tail of a spiral arm."""
    u = np.clip(np.abs(x) / EYE_WIDTH, 0, 1)
    past = np.maximum(np.abs(x) - EYE_WIDTH, 0)
    slope = height * power / EYE_WIDTH
    return -height * (1 - u**power) + slope * TAIL * (1 - np.exp(-past / TAIL))


def upper_lid(x: np.ndarray) -> np.ndarray:
    return -0.05 * x + lid(x, 0.345, 2.2)


def lower_lid(x: np.ndarray) -> np.ndarray:
    return -0.05 * x - lid(x, 0.265, 2.5)


@dataclass
class Eye:
    points: np.ndarray
    strokes: np.ndarray  # The direction and length of the pen stroke at each point.
    parts: np.ndarray


def sample_eye(n: int, rng: np.random.Generator) -> Eye:
    """An iris held between two spiral arms. The upper arm trails off right, the lower arm trails off left."""
    share = dict(iris=0.40, limbus=0.065, rim=0.05, upper=0.30, lower=0.165, dust=0.02)
    count = {k: int(v * n) for k, v in share.items()}
    points, strokes, parts = [], [], []

    def add(part: str, p: np.ndarray, s: np.ndarray) -> None:
        points.append(p), strokes.append(s), parts.append(np.full(len(p), part, "U6"))

    def ring(part: str, r: np.ndarray, theta: np.ndarray, stroke: np.ndarray) -> None:
        p = IRIS + np.stack([r * np.cos(theta), r * np.sin(theta)], -1)
        seen = (p[:, 1] > upper_lid(p[:, 0]) + 0.006) & (p[:, 1] < lower_lid(p[:, 0]) - 0.006)
        add(part, p[seen][: count[part]], stroke[seen][: count[part]])

    m = count["iris"] * 2
    fibre = rng.integers(0, 76, m) / 76 * 2 * np.pi
    q = np.where(rng.random(m) < 0.42, rng.beta(1.3, 4.2, m), rng.beta(1.6, 1.2, m))
    r = PUPIL_RADIUS + 0.012 + q * (IRIS_RADIUS - PUPIL_RADIUS - 0.03)
    theta = fibre + rng.normal(0, 0.017, m) + 0.05 * np.sin(fibre * 11 + r * 22)
    ring("iris", r, theta, np.stack([np.cos(theta), np.sin(theta)], -1) * rng.uniform(0.012, 0.040, m)[:, None])

    for part, radius, width, size in [("limbus", IRIS_RADIUS, 0.007, 0.016), ("rim", PUPIL_RADIUS, 0.004, 0.010)]:
        m = count[part] * 2
        theta = rng.uniform(0, 2 * np.pi, m)
        ring(part, radius + rng.normal(0, width, m), theta, np.stack([-np.sin(theta), np.cos(theta)], -1) * size)

    # Each arm is a sheaf of strands. They leave one corner together and fan out past the other.
    for part, curve, way, depth, strands in [("upper", upper_lid, 1, 0.30, 26), ("lower", lower_lid, -1, 0.20, 18)]:
        m = count[part]
        x = way * (-EYE_WIDTH + 0.01 + (EYE_WIDTH + 1.18) * rng.beta(1.15, 1.25, m))
        offset = np.where(rng.random(m) < 0.40, 0.0, np.floor(rng.random(m) ** 1.5 * strands) / strands)

        def strand(v: np.ndarray) -> np.ndarray:
            u = np.clip((way * v + EYE_WIDTH) / (EYE_WIDTH + 1.2), 0, 1)
            return curve(v) - way * depth * offset * (0.04 + 0.96 * u**1.4) * (1 + 0.10 * np.sin(5 * u + 9 * offset))

        slope = (strand(x + 0.004) - strand(x - 0.004)) / 0.008
        length = rng.uniform(0.010, 0.045, m) * way
        jitter = np.abs(rng.normal(0, 1, m)) * np.where(offset == 0, 0.009, 0.0025) * way
        add(part, np.stack([x, strand(x) - jitter], -1), np.stack([np.ones(m), slope], -1) / np.hypot(1, slope)[:, None] * length[:, None])

    m = count["dust"]
    p = rng.normal(0, 1, (m, 2)) * [0.62, 0.24]
    p = np.where((np.abs(p[:, :1]) < 1.15), p, p * 0.5)
    apart = (p[:, 1] < upper_lid(p[:, 0]) - 0.05) | (p[:, 1] > lower_lid(p[:, 0]) + 0.05)
    add("dust", p[apart], np.zeros((apart.sum(), 2)))
    return Eye(np.concatenate(points), np.concatenate(strokes), np.concatenate(parts))
