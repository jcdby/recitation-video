#!/usr/bin/env python3
"""Tries the image logic on made-up mattes, where the right answer is known. No model, no video.

Usage: selftest.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mattelib as m  # noqa: E402  (sibling module, path set up above)

failures = []


def check(name, ok, detail=''):
    print(f'{"ok  " if ok else "FAIL"}  {name}' + (f'  ({detail})' if detail else ''))
    if not ok:
        failures.append(name)


def blob(alpha, cx, cy, rx, ry):
    y, x = np.mgrid[0 : alpha.shape[0], 0 : alpha.shape[1]]
    alpha[((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1] = 1
    return alpha


# --- tidy -------------------------------------------------------------------------------------
a = np.zeros((200, 300), dtype=np.float32)
blob(a, 150, 100, 50, 70)
blob(a, 280, 20, 3, 3)  # a speck
a[95:103, 146:154] = 0  # a pin-hole
a[60, 170] = 0.01  # a one-pixel pin-hole
clean = m.clean_alpha(a, speck_area=100, hole_area=400)
check('specks go', clean[17:24, 277:284].max() == 0)
check('pin-holes fill', clean[95:103, 146:154].min() > 0.9)
check('a one-pixel hole fills whole, and is not a person of its own', clean[60, 170] == 1 and len(m.find_people(clean)[1]) == 2, clean[60, 170])
check('the person stays', (clean[60:140, 120:180] > 0.9).mean() > 0.95)

# --- telling people apart ---------------------------------------------------------------------
def run(frames, **kw):
    tracker = m.Tracker(**kw)
    kept_all, dropped_all = [], []
    for t, alpha in enumerate(frames):
        labels, areas, boxes = m.find_people(alpha)
        kept, dropped = tracker.step(labels, areas, boxes, t)
        kept_all.append(kept)
        dropped_all.append(dropped)
    return tracker, kept_all, dropped_all


H, W = 300, 600
two_then_one, apart = [], []
for t in range(50):
    x_a, x_b = 120 + t, 420 + t  # two people walking the same way
    alpha = np.zeros((H, W), dtype=np.float32)
    joined = 20 <= t < 30
    if joined:
        blob(alpha, (x_a + x_b) // 2, 150, (x_b - x_a) // 2 + 20, 60)
    else:
        blob(alpha, x_a, 150, 50, 90)
        blob(alpha, x_b, 150, 50, 90)
    two_then_one.append(alpha)
    other = np.zeros((H, W), dtype=np.float32)
    blob(other, x_a, 150, 50, 90)
    blob(other, x_b, 150, 50, 90)
    apart.append(other)

tracker, kept, dropped = run(two_then_one)
numbers = sorted({n for frame in kept for n, _, _ in frame})
check('two people, two numbers', numbers == [1, 2], numbers)
check('both present throughout', all(len(frame) == 2 for frame in kept if not (20 <= kept.index(frame) < 30)))
check('touching people belong together', len(set(tracker.groups().values())) == 1, tracker.groups())

tracker, kept, _ = run(apart)
check('apart, they stay two people', len(set(tracker.groups().values())) == 2, tracker.groups())
check('numbers stay with them', [n for n, _, _ in kept[0]] == [n for n, _, _ in kept[-1]] == [1, 2])

# a hand comes away from the body and is kept; a stray patch appearing alone is not
hand = []
for t in range(30):
    alpha = np.zeros((H, W), dtype=np.float32)
    blob(alpha, 300, 200, 60, 90)
    if t < 5:
        alpha[186:214, 300:400] = 1  # an arm reaching out, part of the body
    else:
        blob(alpha, 380 + 4 * (t - 5), 200, 8, 14)  # the hand on its own, drifting off
    if 12 <= t < 18:
        blob(alpha, 560, 40, 8, 12)  # a patch that was never part of anyone
    hand.append(alpha)
tracker, kept, dropped = run(hand)
hand_numbers = {n for frame in kept for n, _, b in frame if b[2] - b[0] < 40}
stray_numbers = {n for frame in kept for n, _, b in frame if b[1] < 80}
check('a hand that came away stays with its owner', hand_numbers == {1}, hand_numbers)
check('a stray patch is dropped', not stray_numbers, stray_numbers)
check('the stray never got a number', tracker.next_number == 2, tracker.next_number)

# --- camera -----------------------------------------------------------------------------------
rng = np.random.default_rng(3)
texture = rng.random((160, 240)).astype(np.float32)
moved = m.shift_rgba(np.repeat(texture[..., None], 4, axis=-1), 6, -3)[..., 0]
check('camera shift is read off the background', m.camera_shift(texture, moved, np.zeros_like(texture, bool)) == (6, -3),
      m.camera_shift(texture, moved, np.zeros_like(texture, bool)))
people = np.zeros_like(texture, bool)
people[40:120, 90:150] = True
check('…and the people in front do not put it off', m.camera_shift(texture, moved, people) == (6, -3),
      m.camera_shift(texture, moved, people))

path = np.cumsum(0.6 + rng.normal(0, 2.5, 400)).round()  # a slow pan with a shaky hand
moves = m.steady(np.stack([np.diff(np.r_[0.0, path]), np.zeros(len(path))], axis=1), sigma=16)
steadied = path + moves[:, 0]
check('the shake is taken out', np.std(np.diff(steadied)) < 0.25 * np.std(np.diff(path)),
      f'jitter {np.std(np.diff(path)):.2f} → {np.std(np.diff(steadied)):.2f} px')
check('…while the pan is kept', abs((steadied[-1] - steadied[0]) - (path[-1] - path[0])) < 0.02 * abs(path[-1] - path[0]) + 2,
      f'pan {path[-1] - path[0]:.0f} → {steadied[-1] - steadied[0]:.0f} px')
check('…and nothing runs away at the ends', np.abs(moves[:8]).max() < 4 * np.abs(moves[100:300]).max(),
      f'ends {np.abs(moves[:8]).max()}, middle {np.abs(moves[100:300]).max()} px')

# a camera that starts with a lurch and ends with one: the ends must still come out gentle
lurch = np.cumsum(np.r_[9, rng.normal(0, 2, 90), -9]).round()[:, None] * np.array([[1, 0]])
lurch = np.hstack([lurch, np.zeros((len(lurch), 1))])
moves = m.steady(np.diff(lurch, axis=0), sigma=12)
check('a lurching start and end do not throw the ends off', np.abs(moves).max() < 4 * np.std(moves[20:70]) + 2,
      f'largest move {np.abs(moves).max()}, usual {np.std(moves[20:70]):.1f} px')
check('a short clip is left as it is', m.steady(np.ones((2, 2)), sigma=12).tolist() == [[0, 0], [0, 0]])

flat_wall = np.full((160, 240), 0.4, dtype=np.float32)
check('a plain wall gives no shift to take', m.camera_shift(flat_wall, flat_wall, np.zeros_like(flat_wall, bool)) == (0, 0))

# --- laying over backgrounds ------------------------------------------------------------------
rgba = np.zeros((20, 20, 4), dtype=np.uint8)
rgba[5:15, 5:15] = (200, 50, 50, 128)
bg = m.checkerboard(20, 20, cell=5)
flat = m.over(rgba, bg)
check('half-transparent red over the board', abs(flat[10, 10, 0] - 200) <= 2 and abs(flat[10, 10, 2] - 125) <= 3, flat[10, 10].round().astype(int).tolist())
check('one box around all the boxes', m.union_box([(10, 10, 20, 20), (100, 50, 130, 90)], 5, (200, 100)) == (5, 5, 135, 95))
check('nothing around nothing', m.union_box([], 5, (200, 100)) is None)

# --- who is where -----------------------------------------------------------------------------
picture = np.zeros((100, 100), dtype=np.int32)
picture[20:40, 20:40] = 3
picture[60:80, 60:80] = 7
near = m.nearest_person(picture)
check('the pixels between people go to the nearest', near[41, 21] == 3 and near[59, 79] == 7 and near[0, 99] == 3,
      [int(near[41, 21]), int(near[59, 79]), int(near[0, 99])])
check('the people keep themselves', np.array_equal(near[picture > 0], picture[picture > 0]))
check('nobody near is nobody', m.nearest_person(np.zeros((5, 5), dtype=np.int32)).max() == 0)

print()
print('all good' if not failures else f'{len(failures)} FAILED: {failures}')
sys.exit(1 if failures else 0)
