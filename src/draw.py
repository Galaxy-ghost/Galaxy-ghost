# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "pillow"]
# ///
"""Join the paths that flow.py saved into one looping SVG, and draw a still for reduced motion.

    uv run src/draw.py --eye eye.npz --word word.npz --out assets
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from shapes import EYE_WIDTH, IRIS, IRIS_RADIUS, PUPIL_RADIUS, disc_to_page, lower_lid, page_to_disc, sample_eye, upper_lid
from theme import THEMES

WIDTH, HEIGHT, UNIT = 2400, 1160, 1000
TRAIL, EYE_TRAIL = 0.10, 0.015  # Seconds of motion that each streak covers.
SPIN = 1.15

# The score, in seconds.
LOOP = 23.0
EYE_FORMS = (1.0, 4.6)
EYE_BECOMES_WORD = (12.2, 15.6)
WORD_LEAVES = 19.0
LIDS = [(4.95, 1), (5.7, 0), (10.9, 0), (11.03, 1), (11.08, 1), (11.32, 0)]  # 1 is closed.
GAZE = [(6.5, 0), (6.85, -0.27), (7.9, -0.27), (8.4, 0.29), (9.3, 0.29), (9.7, 0)]
PUPIL = [(4.9, 0.085), (5.9, 0.085), (6.4, 0.115), (9.7, 0.115), (10.6, 0.165), (11.1, 0.165), (11.5, 0.135)]
KEY_TIMES = np.array([
    0, 0.5, 1.0, 1.5, *np.linspace(1.8, 4.6, 8), 4.95, 5.12, 5.3, 5.48, 5.7, 6.4, 6.5, 6.6, 6.73, 6.85,
    7.9, 8.02, 8.15, 8.28, 8.4, 9.3, 9.42, 9.56, 9.7, 10.15, 10.6, 10.9, 10.97, 11.03, 11.08, 11.16, 11.24, 11.32,
    12.2, *np.linspace(12.6, 15.6, 10), 17.3, WORD_LEAVES, *np.linspace(19.5, LOOP, 8),
])


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


def cue(score: list[tuple[float, float]], second: float) -> float:
    """Ease from cue to cue."""
    times, values = zip(*score)
    k = int(np.clip(np.searchsorted(times, second) - 1, 0, len(times) - 2))
    return values[k] + (values[k + 1] - values[k]) * float(smooth((second - times[k]) / (times[k + 1] - times[k])))


def pick(eye: np.ndarray, word: np.ndarray, target: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Choose particles that land on the eye and sit evenly inside the letters."""
    tree = cKDTree(word)
    near = tree.query(word, k=16)[0][:, -1]
    solid = near < np.quantile(near, 0.88) * 1.15
    on_eye = cKDTree(target).query(eye)[0] < 0.012
    order = rng.permutation(np.nonzero(solid & on_eye)[0])
    low, high = 0.001, 0.05
    for _ in range(14):
        radius = (low + high) / 2
        blocked, chosen = np.zeros(len(word), bool), []
        for i, close in zip(order, tree.query_ball_point(word[order], radius)):
            if not blocked[i]:
                chosen.append(i)
                blocked[close] = True
        low, high = (radius, high) if len(chosen) > count else (low, radius)
    return np.array(chosen)


def classify(disc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Colour each particle by where it started in the galaxy."""
    r = np.hypot(*disc.T) * rng.lognormal(0, 0.16, len(disc))
    kind = np.select([r < 0.10, r < 0.24, r < 0.60], ["core", "inner", "arm"], "rim").astype("U5")
    arm = np.nonzero((r > 0.26) & (r < 0.95))[0]
    for centre in disc[rng.choice(arm, 24, replace=False)]:
        inside = np.hypot(*(disc - centre).T) < rng.uniform(0.012, 0.034)
        kind[inside & (rng.random(len(disc)) < 0.6)] = "knot"
    return kind


def lids_at(x: np.ndarray, closed: float) -> tuple[np.ndarray, np.ndarray]:
    top, bottom = upper_lid(x), lower_lid(x)
    seam = np.where(np.abs(x) < EYE_WIDTH, 0.22 * top + 0.78 * bottom, 0)
    move = np.where(np.abs(x) < EYE_WIDTH, closed, 0)
    return top + move * (seam - top), bottom + move * (seam - bottom)


class Motion:
    def __init__(self, disc: np.ndarray, eye: np.ndarray, word: np.ndarray, target):
        self.eye, self.word = eye, word
        self.speed = 0.55 / (np.hypot(*disc.T) + 0.28)
        nearest = cKDTree(target.points).query(eye[-1])[1]
        self.strokes, part = target.strokes[nearest], target.parts[nearest]
        self.is_upper, self.is_lower = part == "upper", part == "lower"
        self.is_ball = np.isin(part, ["iris", "limbus", "rim"])

    @staticmethod
    def along(paths: np.ndarray, s: float) -> np.ndarray:
        k = min(int(s * (len(paths) - 1)), len(paths) - 2)
        f = s * (len(paths) - 1) - k
        return paths[k] * (1 - f) + paths[k + 1] * f

    def live_eye(self, p: np.ndarray, second: float) -> np.ndarray:
        """Move the finished eye: gaze, pupil, and lids."""
        closed, pupil = cue(LIDS, second), cue(PUPIL, second)
        q = p.copy()
        arm = p[self.is_ball] - IRIS
        r = np.maximum(np.hypot(*arm.T), 1e-6)
        wide = IRIS_RADIUS - np.maximum(IRIS_RADIUS - r, -0.02) * (IRIS_RADIUS - pupil) / (IRIS_RADIUS - PUPIL_RADIUS)
        ball = IRIS + arm * (wide / r)[:, None] + [cue(GAZE, second), 0]
        top, bottom = lids_at(ball[:, 0], closed)
        q[self.is_ball] = np.stack([ball[:, 0], np.clip(ball[:, 1], top + 0.004, np.maximum(bottom - 0.004, top + 0.004))], -1)
        for members, index, curve in [(self.is_upper, 0, upper_lid), (self.is_lower, 1, lower_lid)]:
            x, y = p[members].T
            rest = curve(x)
            q[members, 1] = y + (lids_at(x, closed)[index] - rest) * np.exp(-np.abs(y - rest) / 0.16)
        return q

    def presence(self, second: float) -> float:
        """How much of the eye is there, 0 to 1."""
        start, end = EYE_FORMS
        return float(smooth((second - start - 2.0) / (end - start - 2.0)) * (1 - smooth((second - EYE_BECOMES_WORD[0]) / 1.0)))

    def at(self, second: float) -> np.ndarray:
        a, b = EYE_BECOMES_WORD
        if second < a:
            s, blend, wound = float(smooth((second - EYE_FORMS[0]) / (EYE_FORMS[1] - EYE_FORMS[0]))), 0.0, 1 - smooth(second / 4.2)
        elif second < WORD_LEAVES:
            u = np.clip((second - a) / (b - a), 0, 1)
            s, blend, wound = 1 - 0.72 * float(np.sin(np.pi * smooth(u)) ** 2), float(smooth((u - 0.2) / 0.6)), 0.7 * np.sin(np.pi * u) ** 2
        else:
            u = (second - WORD_LEAVES) / (LOOP - WORD_LEAVES)
            s, blend, wound = 1 - float(smooth(u / 0.92)), 1.0, smooth(u)
        eye = self.along(self.eye, s)
        weight = self.presence(second)
        if weight > 0:
            eye = eye + weight * (self.live_eye(self.eye[-1], second) - self.eye[-1])
        d = page_to_disc(eye * (1 - blend) + self.along(self.word, s) * blend)
        turn = -SPIN * wound * self.speed
        c, n = np.cos(turn), np.sin(turn)
        return disc_to_page(np.stack([c * d[:, 0] - n * d[:, 1], n * d[:, 0] + c * d[:, 1]], -1))

    def streak(self, second: float) -> tuple[np.ndarray, np.ndarray]:
        head, present = self.at(second), self.presence(second)
        trail = TRAIL + (EYE_TRAIL - TRAIL) * present
        tail = self.at(second - trail) if second > trail else head
        open_ball = np.where(self.is_ball, 1 - cue(LIDS, second), 1)
        return head, tail - self.strokes * (present * open_ball)[:, None]


def to_page(p: np.ndarray) -> np.ndarray:
    return p * UNIT + [WIDTH / 2, HEIGHT / 2]


def pen(head: np.ndarray, tail: np.ndarray) -> str:
    """One path that holds every particle as a short round-capped line, in relative integers."""
    points = np.rint(to_page(np.stack([head, tail], 1).reshape(-1, 2)))
    step = np.diff(points, axis=0, prepend=[[0, 0]]).astype(int).reshape(-1, 4)
    return "".join(f"m{a} {b}l{c} {d}" for a, b, c, d in step).replace(" -", "-")


def animate(attribute: str, values: list) -> str:
    key_times = ";".join(f"{s / LOOP:.4f}" for s in KEY_TIMES[:-1]) + ";1"
    return f'<animate attributeName="{attribute}" values="{";".join(map(str, values))}" keyTimes="{key_times}" dur="{LOOP}s" repeatCount="indefinite"/>'


def sky(theme: dict, rng: np.random.Generator, moving: bool) -> str:
    out = []
    for size, alpha, seconds in [(3, 0.35, 5), (4, 0.5, 7.5), (6, 0.6, 3)]:
        d = "".join(f"M{rng.uniform(0, WIDTH):.0f} {rng.uniform(0, HEIGHT):.0f}h0" for _ in range(240 // size))
        twinkle = f'<animate attributeName="opacity" values="{alpha};{alpha / 4};{alpha}" dur="{seconds}s" repeatCount="indefinite"/>' if moving else ""
        out.append(f'<path d="{d}" stroke="{theme["star"]}" stroke-width="{size}" opacity="{alpha}">{twinkle}</path>')
    return "".join(out)


def glow(theme: dict) -> str:
    bright = [f"{max(1 - smooth((s - 1.2) / 2.0), smooth((s - WORD_LEAVES - 1.6) / 2.2)):.2f}" for s in KEY_TIMES]
    stops = "".join(f'<stop offset="{o}" stop-color="{theme["glow"]}" stop-opacity="{theme["glow_alpha"] * a:.3f}"/>' for o, a in [(0, 1), (0.12, 0.62), (0.35, 0.2), (0.65, 0.05), (1, 0)])
    x, y = WIDTH // 2, HEIGHT // 2
    return f'<radialGradient id="g">{stops}</radialGradient><ellipse cx="{x}" cy="{y}" rx="620" ry="270" transform="rotate(-9 {x} {y})" fill="url(#g)" opacity="0">{animate("opacity", bright)}</ellipse>'


def pupil(theme: dict, motion: Motion, seconds: np.ndarray) -> str:
    """The dark of the pupil, cut by the lids, and the light it reflects."""
    rows = []
    for s in seconds:
        x, r = IRIS[0] + cue(GAZE, s), cue(PUPIL, s) * 0.95
        top, bottom = (float(v[0]) for v in lids_at(np.array([x]), cue(LIDS, s)))
        high, low = np.clip([IRIS[1] - r, IRIS[1] + r], top, max(bottom, top))
        shown = motion.presence(s) ** 6
        cx, cy = to_page(np.array([x, (high + low) / 2]))
        gx, gy = to_page(np.array([x * 0.9 - 0.048, IRIS[1] - 0.052]))
        rows.append((f"{cx:.0f}", f"{cy:.0f}", f"{r * UNIT * shown:.0f}", f"{(low - high) / 2 * UNIT * shown:.0f}", f"{gx:.0f}", f"{gy:.0f}", f"{23 * shown * (gy / UNIT > (top + HEIGHT / 2 / UNIT) + 0.02):.0f}"))
    columns = list(zip(*rows))

    def ellipse(fill: str, names: list[str], picked: list[int]) -> str:
        first = " ".join(f'{n}="{columns[i][0]}"' for n, i in zip(names, picked))
        moves = "".join(animate(n, columns[i]) for n, i in zip(names, picked)) if len(seconds) > 1 else ""
        return f'<ellipse fill="{fill}" {first}>{moves}</ellipse>'

    return ellipse(theme["pupil"], ["cx", "cy", "rx", "ry"], [0, 1, 2, 3]) + ellipse(theme["glint"], ["cx", "cy", "rx", "ry"], [4, 5, 6, 6])


def document(body: str) -> str:
    title = "A galaxy closes into an eye. The eye opens, looks around, looks at you, blinks, and scatters into the word Shinax."
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" aria-label="{title}">'
        f'<title>{title}</title><g fill="none" stroke-linecap="round" stroke-linejoin="round">{body}</g></svg>\n'
    )


LAYERS = ["rim", "arm", "inner", "core", "knot"]


def animated(theme: dict, motion: Motion, kind: np.ndarray, dot: float, rng: np.random.Generator) -> str:
    frames = [motion.streak(s) for s in KEY_TIMES]
    frames[-1] = frames[0]
    settled = [float(smooth((s - 14.0) / 1.6) * (1 - smooth((s - WORD_LEAVES) / 2.0))) for s in KEY_TIMES]
    widths = [f"{dot * (0.5 + 0.5 * w + 0.12 * motion.presence(s)):.1f}" for s, w in zip(KEY_TIMES, settled)]
    body = [sky(theme, rng, moving=True), glow(theme), pupil(theme, motion, KEY_TIMES)]
    word = motion.at(17.3)
    for name in LAYERS:
        members = kind == name
        body.append(
            f'<path stroke="{theme[name]}" stroke-width="{dot}" d="{pen(word[members], word[members])}">'
            f'{animate("d", [pen(h[members], t[members]) for h, t in frames])}{animate("stroke-width", widths)}</path>'
        )
    return document("".join(body))


def still(theme: dict, motion: Motion, kind: np.ndarray, dot: float, rng: np.random.Generator) -> str:
    """The open eye, looking at you."""
    moment = 10.75
    head, tail = motion.streak(moment)
    body = [sky(theme, rng, moving=False), pupil(theme, motion, np.array([moment]))]
    for name in LAYERS:
        members = kind == name
        body.append(f'<path stroke="{theme[name]}" stroke-width="{dot * 0.62:.1f}" d="{pen(head[members], tail[members])}"/>')
    return document("".join(body))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eye", required=True)
    p.add_argument("--word", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--particles", type=int, default=7000)
    p.add_argument("--dot", type=float, default=6.9)
    p.add_argument("--seed", type=int, default=6)
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    eye, word = np.load(a.eye), np.load(a.word)
    disc, eye, word = eye["disc"], eye["paths"], word["paths"]
    target = sample_eye(120_000, rng)
    chosen = pick(eye[-1], word[-1], target.points, a.particles, rng)
    cell = np.floor(word[-1][chosen] / 0.05).astype(int)
    chosen = chosen[np.lexsort([word[-1][chosen, 1], cell[:, 1] * np.where(cell[:, 0] % 2, -1, 1), cell[:, 0]])]
    motion, kind = Motion(disc[chosen], eye[:, chosen], word[:, chosen], target), classify(disc[chosen], rng)
    print(f"{len(chosen)} particles, {len(KEY_TIMES)} key frames")
    for name, theme in THEMES.items():
        for style, draw in [("", animated), ("-still", still)]:
            path = Path(a.out) / f"galaxy-{name}{style}.svg"
            path.write_text(draw(theme, motion, kind, a.dot, np.random.default_rng(a.seed)))
            print(f"{path}  {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
