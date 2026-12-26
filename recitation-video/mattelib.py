"""Image logic for cutting people out of a video: tidying a matte, telling people apart, taking
the shake out of a handheld camera, and laying the result over backgrounds to look at.

Everything here is plain numpy / scipy and knows nothing about files or the model, so it can
be tried on made-up mattes (selftest.py does that).
"""
import numpy as np
from scipy import ndimage

NOTHING = 0.02  # below this a pixel is taken to be background
SOLID = 0.3  # above this a pixel is taken to be part of someone
STEADY_LIMIT = 48  # the most (in pixels) the people are ever moved to take the shake out


def clean_alpha(alpha, speck_area, hole_area, sigma=0.6):
    """Tidy one frame's matte: nothing where there is almost nothing, specks gone, the edge
    softened by a fraction of a pixel, and pin-holes filled in whole."""
    alpha = np.where(alpha < NOTHING, 0, alpha).astype(np.float32)

    solid = alpha > 0.05
    labels, count = ndimage.label(solid)
    if count > 1 and speck_area > 0:
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        specks = np.isin(labels, np.nonzero(sizes < speck_area)[0] + 1)
        alpha[ndimage.binary_dilation(specks, iterations=3)] = 0
        solid = alpha > 0.05
        labels, count = ndimage.label(solid)

    if sigma > 0:
        alpha = ndimage.gaussian_filter(alpha, sigma)

    # A hole is a patch of background that does not reach the edge of the picture, so it can
    # only be a gap in the person's own matte; it is filled after the softening, so that it
    # comes out whole
    if hole_area > 0 and count > 0:
        hole_labels, n_holes = ndimage.label(labels == 0)
        if n_holes > 1:
            edge = np.unique(np.concatenate([hole_labels[0], hole_labels[-1], hole_labels[:, 0], hole_labels[:, -1]]))
            sizes = np.bincount(hole_labels.ravel(), minlength=n_holes + 1)
            inside = np.setdiff1d(np.arange(1, n_holes + 1), edge)
            alpha[np.isin(hole_labels, inside[sizes[inside] < hole_area])] = 1

    alpha[alpha < NOTHING] = 0
    return np.clip(alpha, 0, 1).astype(np.float32)


def find_people(alpha):
    """The solid parts of one frame's matte: a label array (0 where there is no one), each
    label's area, and each label's box (x0, y0, x1, y1), indexed by label."""
    labels, count = ndimage.label(alpha > SOLID)
    areas = np.zeros(count + 1, dtype=np.int64)
    boxes = [None] * (count + 1)
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        areas[i] = np.count_nonzero(labels[sl] == i)
        boxes[i] = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
    return labels, areas, boxes


class Tracker:
    """Numbers the people in a video, so that the same person keeps the same number from frame
    to frame, and people who touch are known to belong together.

    A part counts as the same person as one a moment before if most of it lies where that
    person was, which keeps a hand that has come away from the body with its owner. A part
    that appears where no one was is a new person only if it is reasonably large (5% of the
    largest part in the frame); anything smaller was a speck that slipped through.
    """

    def __init__(self, minor=0.05, belongs=0.5, min_iou=0.1, memory=6):
        self.minor = minor
        self.belongs = belongs
        self.min_iou = min_iou
        self.memory = memory  # frames a person may be out of sight and still be the same person
        self.recent = []  # per remembered frame: a picture whose pixels hold the person's number
        self.next_number = 1
        self.together = set()  # pairs of numbers that were one part at some time
        self.seen = {}  # number -> [first frame, last frame, frames seen, pixels in all]

    def step(self, labels, areas, boxes, frame):
        """Returns (kept, dropped): the people to keep, as (number, area, box), and the labels
        of the parts to wipe out."""
        count = len(areas) - 1
        if count == 0:
            self._remember(None)
            return [], []

        largest = int(areas[1:].max())
        minor = {lab for lab in range(1, count + 1) if areas[lab] < self.minor * largest}
        number_of = {}  # label -> number

        for picture in self.recent:
            if picture is None or len(number_of) == count:
                continue
            # How much of each part now lies over each person remembered from that frame
            joint = picture * (count + 1) + labels
            width = count + 1
            table = np.bincount(joint.ravel(), minlength=self.next_number * width)[: self.next_number * width]
            table = table.reshape(self.next_number, width)
            old_area = table.sum(axis=1)
            old_numbers = np.nonzero(old_area)[0]
            old_numbers = old_numbers[old_numbers > 0]
            if not len(old_numbers):
                continue
            table = table[old_numbers].astype(np.float64)
            overlap = table[:, 1:]
            old_area = table.sum(axis=1)
            in_new = overlap / (areas[None, 1:] + 1e-6)  # how much of each part lies where the person was
            in_old = overlap / (old_area[:, None] + 1e-6)  # how much of the person lies inside each part
            alike = overlap / (old_area[:, None] + areas[None, 1:] - overlap + 1e-6)
            for lab in sorted(range(1, count + 1), key=lambda k: -areas[k]):
                if lab in number_of:
                    continue
                column = lab - 1
                score = np.where(in_new[:, column] >= self.belongs, in_new[:, column],
                                 np.where(alike[:, column] >= self.min_iou, alike[:, column], -1.0))
                hits = np.nonzero(score >= 0)[0]
                if not len(hits):
                    continue
                best = int(old_numbers[hits[np.argmax(score[hits])]])
                number_of[lab] = best
                swallowed = np.nonzero(in_old[:, column] >= self.belongs)[0]
                for other in set(hits) | set(swallowed):  # people who have become one part
                    number = int(old_numbers[other])
                    if number != best:
                        self.together.add(tuple(sorted((best, number))))

        kept, dropped = [], []
        counted = set()  # a person made of several parts is still seen once per frame
        for lab in range(1, count + 1):
            if lab in number_of:
                number = number_of[lab]
            elif lab in minor:
                dropped.append(lab)
                continue
            else:
                number = self.next_number
                self.next_number += 1
                self.seen[number] = [frame, frame, 0, 0]
            number_of[lab] = number
            record = self.seen[number]
            record[1], record[3] = frame, record[3] + int(areas[lab])
            if number not in counted:
                counted.add(number)
                record[2] += 1
            kept.append((number, int(areas[lab]), boxes[lab]))

        lookup = np.zeros(count + 1, dtype=np.int32)
        for lab, number in number_of.items():
            if lab not in dropped:
                lookup[lab] = number
        self._remember(lookup[labels])
        return kept, dropped

    def _remember(self, picture):
        self.recent.insert(0, picture)
        del self.recent[self.memory :]

    def groups(self):
        """Which numbers belong to the same person, as {number: group}, groups numbered from 1
        in order of first appearance."""
        parent = {n: n for n in self.seen}

        def root(n):
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for a, b in self.together:
            parent[root(a)] = root(b)
        order = sorted(self.seen, key=lambda n: self.seen[n][0])
        result, group_of_root = {}, {}
        for n in order:
            r = root(n)
            group_of_root.setdefault(r, len(group_of_root) + 1)
            result[n] = group_of_root[r]
        return result


def _shrink(gray, scale):
    h, w = gray.shape
    H, W = h // scale, w // scale
    return gray[: H * scale, : W * scale].reshape(H, scale, W, scale).mean(axis=(1, 3))


def _blank(gray, people):
    """The frame with the people painted over in the background's average colour."""
    if people.all():
        return np.zeros_like(gray)
    return np.where(people, gray[~people].mean(), gray)


def _misfit(a, b, dx, dy, step=4):
    """How unlike `b` is from `a` moved by (dx, dy), over the part of the frame both cover,
    judged on every `step`-th pixel (the same ones in both, so the alignment is still exact)."""
    h, w = a.shape
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    if ys >= ye or xs >= xe:
        return np.inf
    return float(np.mean((b[ys:ye:step, xs:xe:step] - a[ys - dy : ye - dy : step, xs - dx : xe - dx : step]) ** 2))


def camera_shift(before, after, ignore, scale=2):
    """How far the picture moved from `before` to `after`, as whole (dx, dy) pixels, read off the
    background alone: the two frames, with the people painted out, are slid against each other
    until they line up. First roughly on a shrunk copy, then to the pixel. Nothing is returned
    when the background is too plain to measure (then the frame counts as still)."""
    people = _shrink(ignore.astype(np.float32), scale) > 0.02
    if people.all():
        return 0, 0
    a, b = _blank(_shrink(before, scale), people), _blank(_shrink(after, scale), people)
    H, W = a.shape
    window = np.outer(np.hanning(H), np.hanning(W))
    cross = np.fft.fft2((a - a.mean()) * window) * np.conj(np.fft.fft2((b - b.mean()) * window))
    cross /= np.abs(cross) + 1e-6
    peak = np.fft.ifft2(cross).real
    dy, dx = np.unravel_index(int(np.argmax(peak)), peak.shape)
    dy = dy - H if dy > H // 2 else dy
    dx = dx - W if dx > W // 2 else dx
    cx, cy = -int(dx) * scale, -int(dy) * scale

    a, b = _blank(before, ignore), _blank(after, ignore)
    still = _misfit(a, b, 0, 0)
    best, misfit = (cx, cy), np.inf
    for y in range(cy - scale + 1, cy + scale):  # the rough answer is right to within `scale` pixels
        for x in range(cx - scale + 1, cx + scale):
            m = _misfit(a, b, x, y)
            if m < misfit:
                best, misfit = (x, y), m
    # A shift is only believed if lining the frames up makes them clearly more alike than leaving them
    return best if misfit < 0.97 * still else (0, 0)


def _straight(points):
    """The straight line, fitted to the points, at each of them, and its slope."""
    t = np.arange(len(points), dtype=np.float64)
    t -= t.mean()
    slope = (t[:, None] * (points - points.mean(axis=0))).sum(axis=0) / (t ** 2).sum()
    return points.mean(axis=0) + np.outer(t, slope), slope


def steady(shifts, sigma, limit=STEADY_LIMIT):
    """Split the background's path into its slow drift and its shake, and return, per frame,
    how far to move the people to take the shake out: they then follow the drift only, so any
    slow panning is kept while they no longer shiver with the hand that held the camera."""
    shifts = np.asarray(shifts, dtype=np.float64)
    n = len(shifts)
    if n < 3 or sigma <= 0:
        return np.zeros_like(shifts, dtype=int)
    path = np.cumsum(shifts, axis=0)
    # Past both ends the path is carried on in a straight line: the line fitted to the first
    # and the last stretch of it, so one shaky step does not send the smoothing off
    k = int(4 * sigma)
    stretch = max(3, min(n, int(round(2 * sigma)) | 1))  # odd, so that a point sits in the middle
    head, slope = _straight(path[:stretch])
    tail, end_slope = _straight(path[-stretch:])
    before = head[0] - slope * np.arange(k, 0, -1)[:, None]
    after = tail[-1] + end_slope * np.arange(1, k + 1)[:, None]
    drift = ndimage.gaussian_filter1d(np.concatenate([before, path, after]), sigma, axis=0, mode='nearest')[k:-k]
    return np.clip(np.rint(drift - path), -limit, limit).astype(int)


def shift_rgba(rgba, dx, dy):
    """Moves a whole transparent frame by whole pixels; what is uncovered is left empty."""
    h, w = rgba.shape[:2]
    out = np.zeros_like(rgba)
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    if ys < ye and xs < xe:
        out[ys:ye, xs:xe] = rgba[ys - dy : ye - dy, xs - dx : xe - dx]
    return out


def checkerboard(w, h, cell=16, light=235, dark=200):
    y, x = np.mgrid[0:h, 0:w]
    shade = np.where(((x // cell) + (y // cell)) % 2, light, dark).astype(np.float32)
    return np.stack([shade] * 3, axis=-1)


def over(rgba, background):
    """An RGBA frame, as uint8, laid over an RGB background picture."""
    a = rgba[..., 3:4].astype(np.float32) / 255
    return rgba[..., :3].astype(np.float32) * a + background * (1 - a)


def nearest_person(picture):
    """Who each pixel of a person-map (see Tracker) belongs to: the number of the nearest solid
    part, so that soft edges and small gaps go with the person beside them."""
    solid = picture > 0
    if not solid.any():
        return picture
    _, (rows, cols) = ndimage.distance_transform_edt(~solid, return_indices=True)
    return picture[rows, cols]


def union_box(boxes, pad, size):
    """One box around all the boxes given, widened by `pad` and kept inside the frame."""
    w, h = size
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    return (max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad))
