#!/usr/bin/env python3
"""Cut the people in a video out of their background, into transparent frames. Everything runs
on this machine; nothing is uploaded.

Usage: person_cut.py <video> [--out DIR] [options]

Writes, in <out> (default out/<video name>/):
    png/NNNNN.png   one transparent frame per source frame, cropped to the people
    cut.json        where that crop sits in the source frame, who is in it, and how it went
    review.jpg      a few frames over a checkerboard and over a plain colour
    preview.mp4     the whole cut over a plain colour, to look for flicker and holes
    people/NN/…     the same for one person each, with --split
    alpha.mov       a ProRes 4444 video with transparency, with --mov
"""
import argparse
import ctypes
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mattelib import (NOTHING, STEADY_LIMIT, Tracker, camera_shift, checkerboard, clean_alpha,  # noqa: E402
                      find_people, nearest_person, over, shift_rgba, steady, union_box)

MODEL_DIR = HERE / 'vendor' / 'rvm-src' / 'rvm'
WEIGHTS = HERE / 'vendor' / 'rvm-weights' / 'rvm_mobilenetv3.pth'
PREVIEW_BACKGROUND = np.array([128, 140, 148], dtype=np.float32)  # mid-grey: shows both dark hair and light sleeves
PAD = 16  # transparent margin left around the people
OUR_FOLDERS = ('png', 'people', 'frames')  # the only things here are ever removed


def rectangle(text):
    try:
        x, y, w, h = (int(v) for v in text.split(','))
        assert w > 0 and h > 0
        return x, y, w, h
    except Exception:
        raise argparse.ArgumentTypeError(f'"{text}" is not X,Y,W,H with whole numbers') from None


def parse_args():
    ap = argparse.ArgumentParser(
        description='Cut the people in a video out of their background, into transparent frames. Runs locally.',
        epilog='Keep the camera still and the person well lit and clear of things their own colour, and look at\n'
               'review.jpg and preview.mp4 before trusting the result. The limits are listed in README.md.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument('video')
    ap.add_argument('--out', metavar='DIR', help='where to write (default out/<video name>/)')
    ap.add_argument('--overwrite', action='store_true', help='write into a folder that already holds a cut')
    ap.add_argument('--start', type=int, default=0, metavar='N', help='first frame to cut (default 0)')
    ap.add_argument('--limit', type=int, default=0, metavar='N', help='stop after N frames (default all)')
    ap.add_argument('--ratio', type=float, metavar='R', help='working resolution as a fraction of the frame (default: chosen from the size)')
    ap.add_argument('--device', default='auto', choices=['auto', 'mps', 'cuda', 'cpu'], help='what to run the model on (default: the best there is)')
    ap.add_argument('--split', action='store_true', help='also write one folder per person, under people/')
    ap.add_argument('--only', type=rectangle, action='append', default=[], metavar='X,Y,W,H',
                    help='keep only the people who are ever inside this rectangle of the frame; may be repeated')
    ap.add_argument('--exclude', type=rectangle, action='append', default=[], metavar='X,Y,W,H',
                    help='this rectangle of the frame is background, whatever the model thinks; may be repeated')
    ap.add_argument('--stabilize', type=float, metavar='SIGMA', help='take the camera shake out of the people (SIGMA in frames; 8-20)')
    ap.add_argument('--stabilize-xy', action='store_true', help='…up and down as well as sideways (needs --stabilize)')
    ap.add_argument('--smooth', type=float, default=0, metavar='K', help='blend each matte with the one before, 0-0.5, if the outline flickers (default off)')
    ap.add_argument('--mov', action='store_true', help='also write a ProRes 4444 video with transparency, full frame (needs ffmpeg)')
    ap.add_argument('--keep-frames', action='store_true', help='keep the working frames in frames/ (they take a lot of room)')
    args = ap.parse_args()
    if not 0 <= args.smooth <= 0.5:
        ap.error('--smooth must be between 0 and 0.5')
    if args.stabilize is not None and args.stabilize <= 0:
        ap.error('--stabilize must be above 0')
    if args.stabilize_xy and args.stabilize is None:
        ap.error('--stabilize-xy needs --stabilize')
    if args.ratio is not None and not 0 < args.ratio <= 1:
        ap.error('--ratio must be above 0 and at most 1')
    return args


def pick_device(name):
    if name != 'auto':
        return name
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def quarter_turns(frame, stream):
    """How many quarter turns against the clock a frame needs to stand upright. Phone videos are
    often stored on their side, with a note saying how to turn them for showing: a 3×3 matrix, in
    fixed point, that comes with the frames (PyAV 12 hands the angle out on the stream instead)."""
    try:
        note = frame.side_data.get('DISPLAYMATRIX')
        if note is not None:
            matrix = np.frombuffer(ctypes.string_at(note.buffer_ptr, note.buffer_size), dtype=np.int32).reshape(3, 3) / 65536
            degrees = -np.degrees(np.arctan2(matrix[0, 1], matrix[0, 0]))
        else:
            degrees = float(stream.side_data.get('DISPLAYMATRIX') or 0)
    except (AttributeError, TypeError, ValueError):  # no note to be had, in whatever shape
        return 0
    if not np.isfinite(degrees):
        return 0
    turns = int(round(degrees / 90))  # only whole quarter turns are handled
    return turns % 4 if abs(degrees - 90 * turns) < 1 else 0


def load_model(device):
    if not (MODEL_DIR / 'model').exists() or not WEIGHTS.exists():
        sys.exit(f'The matting model is missing: expected {MODEL_DIR} and {WEIGHTS}. Run get_model.py first (see README).')
    sys.path.insert(0, str(MODEL_DIR))
    from model import MattingNetwork  # noqa: E402  (RobustVideoMatting, vendored)

    net = MattingNetwork('mobilenetv3').eval().to(device)
    net.load_state_dict(torch.load(str(WEIGHTS), map_location=device, weights_only=True))
    return net


def video_pipe(path, w, h, fps, pix_fmt, kind):
    """A ffmpeg process waiting for raw frames on its standard input, or None without ffmpeg."""
    if not shutil.which('ffmpeg'):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    # Encoders want even sizes; the odd row or column, if any, is filled with transparency
    even = 'pad=width=ceil(iw/2)*2:height=ceil(ih/2)*2' + (':color=black@0.0' if kind == 'prores' else '')
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', pix_fmt, '-s', f'{w}x{h}', '-r', f'{fps:.6f}', '-i', '-']
    if kind == 'preview':
        cmd += ['-vf', even, '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p']
    else:
        cmd += ['-vf', even, '-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuva444p10le', '-vendor', 'apl0']
    return subprocess.Popen(cmd + [str(path)], stdin=subprocess.PIPE)


def close(pipe):
    if pipe:
        pipe.stdin.close()
        pipe.wait()


def save_review(path, tiles, frame_numbers, tile_width):
    """One sheet, three frames to a row: over a checkerboard, which shows every soft or missing
    edge, then over a plain colour, which shows what a composite looks like."""
    th = tile_width * tiles[0].shape[0] / tiles[0].shape[1]
    scale = tile_width / tiles[0].shape[1] if th <= 440 else 440 / tiles[0].shape[0]
    tw, th = int(round(tiles[0].shape[1] * scale)), int(round(tiles[0].shape[0] * scale))
    per_row = min(3, len(tiles))
    rows = -(-len(tiles) // per_row)
    board = checkerboard(tiles[0].shape[1], tiles[0].shape[0])
    plain = np.empty_like(board)
    plain[:] = PREVIEW_BACKGROUND
    cell = th + 22
    sheet = Image.new('RGB', (per_row * (tw + 6), 2 * rows * cell + 6), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, rgba in enumerate(tiles):
        for kind, background in enumerate((board, plain)):
            x = (i % per_row) * (tw + 6)
            y = kind * (rows * cell + 6) + (i // per_row) * cell
            frame = Image.fromarray(over(rgba, background).round().astype(np.uint8)).resize((tw, th), Image.LANCZOS)
            sheet.paste(frame, (x, y))
            draw.text((x + 4, y + th + 4), f'frame {frame_numbers[i]}', fill=(40, 40, 40))
    sheet.save(path, quality=90)


def preview_frame(rgba, piece, move, colour):
    """The frame laid over a plain colour, worked out only where there is anything to lay over it."""
    frame = np.empty(rgba.shape[:2] + (3,), dtype=np.uint8)
    frame[:] = colour.astype(np.uint8)
    if piece:
        h, w = rgba.shape[:2]
        dx, dy = int(move[0]), int(move[1])
        x0, y0 = max(0, piece[0] + min(dx, 0)), max(0, piece[1] + min(dy, 0))
        x1, y1 = min(w, piece[2] + max(dx, 0)), min(h, piece[3] + max(dy, 0))
        frame[y0:y1, x0:x1] = over(rgba[y0:y1, x0:x1], colour).round().astype(np.uint8)
    return frame


def ranges(flags):
    """[False, True, True, False, True] → [[1, 2], [4, 4]]"""
    out, start = [], None
    for i, on in enumerate(list(flags) + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append([start, i - 1])
            start = None
    return out


def read_rgba(path):
    return np.array(Image.open(path))


def main():
    args = parse_args()
    video = Path(args.video)
    if not video.is_file():
        sys.exit(f'No such video: {video}')
    out = Path(args.out) if args.out else Path('out') / video.stem
    if (out / 'cut.json').exists() and not args.overwrite:
        sys.exit(f'{out} already holds a cut; pass --overwrite to replace it')
    if (out / 'cut.json').exists() or (out / 'frames').is_dir():  # an earlier cut, or one that was cut short
        for stale in OUR_FOLDERS:
            shutil.rmtree(out / stale, ignore_errors=True)
    elif any((out / d).exists() for d in OUR_FOLDERS):
        sys.exit(f'{out} has a png or people folder that was not written here; choose another --out')
    device = pick_device(args.device)
    net = load_model(device)  # before anything is made: with no model, nothing is left behind
    work = out / 'frames'
    (out / 'png').mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True)

    container = av.open(str(video))
    stream = container.streams.video[0]
    turns = None  # how far each frame must be turned to stand upright, once the first one is read
    fps = float(stream.average_rate or 30)
    seconds = float(stream.duration * stream.time_base) if stream.duration else 0
    estimate = max(0, int(seconds * fps) - args.start)
    tracker = Tracker()
    marks = bool(args.split or args.only)  # then every frame must remember who is where
    print(f'{video.name}: {fps:.3f} frames/s, about {seconds:.1f} s; model on {device}', flush=True)

    # Pass 1: the model, frame by frame. Each frame is tidied and set down as just the piece of
    # it that has people in it; the crop is only known once every frame has been seen
    started = time.time()
    rec = [None] * 4
    ratio = args.ratio
    prev_alpha = prev_gray = None
    shifts, areas, frame_parts, pieces = [], [], [], []  # per frame: how the background moved, how much person there is, who is where, where the piece sits
    written = 0
    w = h = 0
    with torch.no_grad():
        for n, frame in enumerate(container.decode(stream)):
            if n < args.start:
                continue
            if args.limit and written >= args.limit:
                break
            img = frame.to_ndarray(format='rgb24')
            if turns is None:  # read the note on the first frame
                turns = quarter_turns(frame, stream)
                if turns:
                    print(f'  stored on its side: turning it {turns * 90}° to stand upright', flush=True)
            if turns:
                img = np.ascontiguousarray(np.rot90(img, turns))
            h, w = img.shape[:2]
            if ratio is None:  # the model looks at a shrunk copy: half size works well at 720p, bigger frames shrink more
                ratio = round(min(1.0, max(0.2, 0.5 * 720 / min(w, h))), 2)
                print(f'  {w}×{h}, working at {ratio:g} of the frame', flush=True)
            source = torch.from_numpy(img).to(device).permute(2, 0, 1).float().div_(255)[None, None]
            fgr, pha, *rec = net(source, *rec, ratio)
            rgb = (fgr[0, 0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            alpha = pha[0, 0, 0].cpu().numpy().astype(np.float32)

            if args.smooth and prev_alpha is not None:
                alpha = (1 - args.smooth) * alpha + args.smooth * prev_alpha
            prev_alpha = alpha
            for x, y, rw, rh in args.exclude:
                alpha[y : y + rh, x : x + rw] = 0
            by_area = (w * h) / (1280 * 720)  # the sizes below are for a 720p frame
            alpha = clean_alpha(alpha, speck_area=150 * by_area, hole_area=300 * by_area)
            labels, part_areas, part_boxes = find_people(alpha)
            kept, dropped = tracker.step(labels, part_areas, part_boxes, n)
            for label in dropped:
                alpha[labels == label] = 0
            frame_parts.append([(number, box) for number, _, box in kept])

            if args.stabilize:
                gray = img.mean(axis=2, dtype=np.float32)
                shifts.append(camera_shift(prev_gray, gray, alpha > NOTHING) if prev_gray is not None else (0, 0))
                prev_gray = gray
            areas.append(float(alpha.sum()))

            piece = union_box([box for _, _, box in kept], PAD + STEADY_LIMIT, (w, h))
            pieces.append(piece)
            if piece:
                px0, py0, px1, py1 = piece
                alpha8 = (alpha * 255).round().astype(np.uint8)
                Image.fromarray(np.dstack([rgb, alpha8])[py0:py1, px0:px1]).save(work / f'{written:05d}.png', compress_level=0)
                if marks:
                    picture = tracker.recent[0]
                    Image.fromarray(picture[py0:py1, px0:px1].astype(np.uint16)).save(work / f'{written:05d}.png.people.png')

            written += 1
            if written % 30 == 0:
                rate = written / (time.time() - started)
                total = args.limit or estimate
                left = f', {max(0, (total - written) / rate):.0f} s left' if total else ''
                print(f'  frame {written}' + (f'/{total}' if total else '') + f'  {rate:.1f} frames/s{left}', flush=True)
    container.close()
    took = time.time() - started

    area = np.array(areas)
    if not written:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit('No frames read; --start may be past the end of the video.')
    if not area.any():
        shutil.rmtree(work, ignore_errors=True)
        sys.exit('No people found in these frames; nothing written.')

    # Who is who: numbers that were ever one part belong to the same person
    groups = tracker.groups()
    parts_of = {g: [n for n in groups if groups[n] == g] for g in set(groups.values())}

    def passes(box, rect):
        x, y, rw, rh = rect
        return not (box[2] <= x or box[0] >= x + rw or box[3] <= y or box[1] >= y + rh)

    if args.only:
        wanted = {number for frame in frame_parts for number, box in frame if any(passes(box, rect) for rect in args.only)}
        parts_of = {g: [n for n in ns if n in wanted] for g, ns in parts_of.items()}
        parts_of = {g: ns for g, ns in parts_of.items() if ns}
    people = []
    for g, ns in sorted(parts_of.items()):
        for n in ns:
            first, last, seen, pixels = tracker.seen[n]
            people.append({'person': g, 'part': n, 'first': first, 'last': last, 'frames': seen, 'meanArea': round(pixels / seen)})
    chosen_parts = [n for ns in parts_of.values() for n in ns]

    # Pass 2: move the people if the camera shook, cut each one out, and lay them over backgrounds to look at
    moves = steady(shifts, args.stabilize) if args.stabilize else np.zeros((written, 2), dtype=int)
    if not args.stabilize_xy:
        moves[:, 1] = 0

    def boxes_of(parts):
        chosen = set(parts)
        return [(box[0] + int(moves[i][0]), box[1] + int(moves[i][1]), box[2] + int(moves[i][0]), box[3] + int(moves[i][1]))
                for i, frame in enumerate(frame_parts) for number, box in frame if number in chosen]

    crop = union_box(boxes_of(chosen_parts), PAD, (w, h))
    if crop is None:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit('Nobody is ever inside the --only rectangle; nothing written.')
    per_person = {g: union_box(boxes_of(ns), PAD, (w, h)) for g, ns in parts_of.items()}

    preview = video_pipe(out / 'preview.mp4', w, h, fps, 'rgb24', 'preview')
    movie = video_pipe(out / 'alpha.mov', w, h, fps, 'rgba', 'prores') if args.mov else None
    movies = {g: video_pipe(out / 'people' / f'{g:02d}' / 'alpha.mov', w, h, fps, 'rgba', 'prores')
              for g in per_person} if args.split and args.mov else {}
    sample = sorted({round(i * (written - 1) / 5) for i in range(6)})
    look_at = set(sample)
    keep_chosen = np.zeros(tracker.next_number, dtype=bool)
    keep_chosen[chosen_parts] = True
    x0, y0, x1, y1 = crop
    tiles = []
    for i in range(written):
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        who = np.zeros((h, w), dtype=np.int32) if marks else None
        piece = pieces[i]
        if piece:
            px0, py0, px1, py1 = piece
            rgba[py0:py1, px0:px1] = read_rgba(work / f'{i:05d}.png')
            if marks:
                who[py0:py1, px0:px1] = nearest_person(read_rgba(work / f'{i:05d}.png.people.png').astype(np.int32))
        if marks:
            rgba[..., 3] *= keep_chosen[who]
        if moves[i].any():
            rgba = shift_rgba(rgba, *moves[i])
            if marks:
                who = shift_rgba(who, *moves[i])
        Image.fromarray(rgba[y0:y1, x0:x1]).save(out / 'png' / f'{i:05d}.png', compress_level=3)
        if preview:
            preview.stdin.write(preview_frame(rgba, pieces[i], moves[i], PREVIEW_BACKGROUND).tobytes())
        if movie:
            movie.stdin.write(rgba.tobytes())
        if args.split:
            for g, ns in parts_of.items():
                here = np.zeros(tracker.next_number, dtype=bool)
                here[ns] = True
                layer = rgba.copy()
                layer[..., 3] = rgba[..., 3] * here[who]
                qx0, qy0, qx1, qy1 = per_person[g]
                folder = out / 'people' / f'{g:02d}' / 'png'
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(layer[qy0:qy1, qx0:qx1]).save(folder / f'{i:05d}.png', compress_level=3)
                if g in movies:
                    movies[g].stdin.write(layer.tobytes())
        if i in look_at:
            tiles.append(rgba)
    for pipe in (preview, movie, *movies.values()):
        close(pipe)
    save_review(out / 'review.jpg', tiles, [s + args.start for s in sample], 440)

    # Where the amount of person jumps from one frame to the next, something may have been lost or gained
    jumps = np.abs(np.diff(area)) > np.maximum(0.35 * area[1:], 0.02 * area.mean())
    report = {
        'video': video.name, 'width': w, 'height': h, 'fps': round(fps, 6),
        'start': args.start, 'frames': written, 'seconds': round(written / fps, 3),
        'crop': {'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0},
        'people': people,
        'stabilized': bool(args.stabilize),
        'largestMove': [int(np.abs(moves[:, 0]).max()), int(np.abs(moves[:, 1]).max())],
        'meanArea': round(float(area.mean())),
        'check': [[a + args.start, b + args.start] for a, b in ranges(jumps)],  # frame ranges worth a look
        'settings': {'ratio': ratio, 'smooth': args.smooth, 'only': args.only, 'exclude': args.exclude,
                     'stabilize': args.stabilize, 'stabilizeXy': args.stabilize_xy, 'device': device},
        'secondsPerFrame': round(took / written, 3),
    }
    (out / 'cut.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    if args.split:
        for g, (qx0, qy0, qx1, qy1) in per_person.items():
            folder = out / 'people' / f'{g:02d}'
            one = dict(report, crop={'x': qx0, 'y': qy0, 'w': qx1 - qx0, 'h': qy1 - qy0}, people=[p for p in people if p['person'] == g])
            (folder / 'cut.json').write_text(json.dumps(one, indent=1, ensure_ascii=False))
    if not args.keep_frames:
        shutil.rmtree(work, ignore_errors=True)

    # What came out
    print(f'\n{written} frames in {time.time() - started:.0f} s → {out}/')
    print(f'  png/          {x1 - x0}×{y1 - y0} px, everyone in every frame')
    for p in people:
        several = len(parts_of[p['person']]) > 1
        print(f"  person {p['person']}{' (part ' + str(p['part']) + ')' if several else ''}: frames {p['first']}–{p['last']}")
    if args.only and len(parts_of) < len(set(groups.values())):
        left_out = len(set(groups.values())) - len(parts_of)
        print(f'  --only left out {left_out} other{"s" if left_out != 1 else ""}')
    if args.split:
        print('  people/NN/    one folder per person' + (', each with alpha.mov' if args.mov else ''))
    if preview:
        print('  preview.mp4   over grey: look for flicker, holes and bits of background')
    if movie:
        print('  alpha.mov     ProRes 4444 with transparency, full frame')
    if (args.mov and not movie) or not preview:
        print('  (no ffmpeg found: the videos were not written)')
    print('  review.jpg, cut.json')
    if report['check']:
        spans = ', '.join(f'{a}–{b}' if a != b else str(a) for a, b in report['check'])
        print(f'  worth a look, the amount of person jumps here: frames {spans}')
    if args.stabilize and not any(report['largestMove']):
        print('  --stabilize found nothing to take out: the background may be too plain to measure')


if __name__ == '__main__':
    main()
