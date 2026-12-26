# person-cut

Cut the people out of a video into transparent frames, on your own machine. Nothing is uploaded anywhere.

Give it any video file — `.mov` or `.mp4`, H.264, HEVC or ProRes, landscape or portrait: a phone clip, a recording of a talk or a performance — and you get one transparent PNG per frame with just the people in it, ready to drop onto another background in any editor or in ffmpeg. A ProRes 4444 with transparency is optional.

The matting model is [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting); around it, this tool tidies each frame, keeps track of who is who, can write one set of frames per person, and can take camera shake out. **Read [Limits](#limits) before trusting a result.**

## See it work

![On the left the source, a phone clip filmed hand-held at night; on the right the cut-out, over a checkerboard](recitation-video/examples/night-clip/compare.gif)

On the left the source, a phone clip filmed hand-held at night; on the right what came out, over a checkerboard. It is the first six seconds of a complete run that is kept in this repository: [the example](#example-night-clip), with its files, the command, and what is not perfect about it.

## Quick start

The whole program is in the one folder of this repository, `recitation-video`; the commands below are run from inside it.

Needs Python 3.9 or later (tried on 3.12). On a Mac with Apple silicon it uses the GPU (MPS); on a machine with an NVIDIA GPU it uses CUDA; otherwise the processor.

```bash
cd recitation-video
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # torch alone is a download of a few hundred MB
.venv/bin/python get_model.py        # once: fetches the model code and weights, about 20 MB
.venv/bin/python selftest.py         # optional: checks of the image logic, no video needed
.venv/bin/python person_cut.py my_video.mp4
```

Then look at `out/my_video/review.jpg` and `out/my_video/preview.mp4`.

`ffmpeg` on the PATH is needed for `preview.mp4` and `alpha.mov`; everything else works without it (`brew install ffmpeg`, `apt install ffmpeg`, …).

## Options

```
person_cut.py <video> [--out DIR] [options]

  --out DIR             where to write (default out/<video name>/)
  --start N             first frame to cut (default 0)
  --limit N             stop after N frames: try a stretch of a long video first
  --split               also write one folder per person, under people/
  --only X,Y,W,H        keep only the people who are ever inside this rectangle of the frame; may be repeated
  --exclude X,Y,W,H     this rectangle of the frame is background, whatever the model thinks; may be repeated
  --stabilize SIGMA     take camera shake out of the people (SIGMA in frames; try 12)
  --stabilize-xy        …up and down as well as sideways (default: sideways only)
  --smooth K            blend each matte with the one before (0-0.5) if the outline flickers
  --ratio R             working resolution as a fraction of the frame (default 0.5 at 720p, 0.33 at 1080p)
  --mov                 also write alpha.mov: ProRes 4444 with transparency, full frame
  --device auto|mps|cuda|cpu
  --overwrite           replace a cut already in the output folder
  --keep-frames         keep the working frames in frames/ (they take a lot of room)
```

`X,Y,W,H` rectangles are in pixels of the frame as it is shown (the top-left corner is `0,0`), with the video turned upright first if it was stored on its side.

Typical uses:

```bash
# two people in the frame, and you want them apart
person_cut.py duo.mp4 --split

# a clip of a stage, shot hand-held: only the speaker, steadied
person_cut.py talk.mp4 --only 400,0,500,720 --stabilize 12 --stabilize-xy

# a person far away in a wide shot: work at a higher resolution
person_cut.py wide.mp4 --ratio 0.8
```

## What comes out

```
out/<video name>/
  png/00000.png …    one RGBA frame per source frame, all the same size: the people, on transparency
  cut.json           how many frames, how fast; where png/ sits in the source frame; who was found; where to look twice
  review.jpg         six frames over a checkerboard (shows every soft or missing edge) and over plain grey (shows a composite)
  preview.mp4        the whole cut over plain grey: look for flicker, holes and bits of the old background
  people/01/ …       with --split: png/ and cut.json for one person each
  alpha.mov          with --mov: the same frames, full size, in ProRes 4444 with transparency
```

`cut.json`, in short:

```json
{
 "width": 1280, "height": 720, "fps": 30.0, "frames": 458, "start": 0,
 "crop": {"x": 350, "y": 16, "w": 472, "h": 704},
 "people": [{"person": 1, "part": 1, "first": 0, "last": 457, "frames": 458, "meanArea": 158163}],
 "check": [],
 "stabilized": true, "largestMove": [2, 0]
}
```

`crop` says where the top-left corner of every `png/` frame lies in the source frame. `check` lists the frame ranges where the amount of person jumped from one frame to the next — where something may have been lost or picked up. `people` lists who was found (`first`, `last`: the frames they are in; `meanArea`: roughly how big they are in pixels), and `part` is the piece of a person that was tracked as one — a person made of two parts, say a body and a hand that came away, gets two lines.

To lay the people over a new background with ffmpeg (30 = `fps`, `350:16` = `crop.x:crop.y`):

```bash
ffmpeg -i background.mp4 -framerate 30 -i out/my_video/png/%05d.png \
  -filter_complex "[0:v][1:v]overlay=350:16" -c:v libx264 -crf 18 -pix_fmt yuv420p composite.mp4
```

## Example: night clip

[`recitation-video/examples/night-clip/`](recitation-video/examples/night-clip/) is a complete run, kept in the repository so that you can see what to expect and compare your own run with it.

The source is a screen recording of a phone video: a woman walking at night along a railing, filmed hand-held. It is small, 566×284 pixels, and 11.2 seconds long, 320 frames. The command, run from `recitation-video/`:

```bash
.venv/bin/python person_cut.py examples/night-clip/source.mov --mov
```

It took half a minute and found one person, in every frame.

![One frame: the source, then the cut-out over a checkerboard, then the cut-out over a new background](recitation-video/examples/night-clip/stills.jpg)

What is in the folder:

| File | What it is |
|---|---|
| `source.mov` | the input, as it was given |
| `compare.mp4` | the whole clip, source beside cut-out (1.2 MB) |
| `compare.gif` | the first six seconds of that, looping |
| `stills.jpg` | one frame: the source, over a checkerboard, over a new background |
| `preview.mp4`, `review.jpg`, `cut.json` | what the tool wrote, as it wrote it |
| `png/` | three of the 320 transparent frames (`00064`, `00191`, `00319`); the whole set is 57 MB |

`compare.mp4`, `compare.gif` and `stills.jpg` were made from the tool's output for this page; the tool does not write them itself.

What is good, and what is not:

- The railing and the road behind her are gone in every frame; face and hair are whole.
- The outline is soft, because the source is only 566×284. The tool cannot put back detail the source has not got; the same clip at 1080p would come out much crisper.
- While her hand is up at her head, from 2.9 to 3.7 seconds, a few specks of the railing stay in beside the arm.
- The hand is blurred in the source and stays blurred: the cut-out keeps the motion blur.
- The camera shake is left in. `--stabilize 12` would take it out.

## How it works

1. **The model.** Robust Video Matting (MobileNetV3) reads the video in order, remembering what it saw, and gives for every frame a matte — how opaque each pixel is — and the colours of what is in front. It looks at a shrunk copy of the frame, which is why the working resolution (`--ratio`) is a quality/speed trade-off.
2. **Tidying.** Pixels that are almost transparent are cleared, specks are dropped, pin-holes in a person are filled, and the edge is softened by half a pixel.
3. **Who is who.** The solid parts of each frame are matched with those of the frames before: a part that mostly lies where somebody was belongs to that person, so a hand that comes away from the body stays with its owner. A small part that appears where nobody was is a speck and goes. People who touch are noted as belonging together.
4. **The camera** (`--stabilize`). How far the background moved from one frame to the next is measured on the background alone, with the people blanked out. The path is split into slow movement and shake; the people are shifted by the shake, so they follow the slow movement only.
5. **Cutting out.** The frames are re-read from a temporary store, shifted if asked, cropped to one box that holds everyone in every frame, and written as PNG (and as video).

Everything runs in two passes over the frames so that memory stays flat however long the video: pass 1 runs the model and sets each tidied frame down on disk, pass 2 cuts them out.

## Limits

**What it will cut out**

- **It finds what stands out, not "people" as such.** The model was trained on people, so people come out best, but anything else that stands apart from the background — a picture on a wall, a chair, a pet, a lamp — can come out too and be counted as a person. Keep such things out of the shot, or use `--only` / `--exclude`.
- **People need to be reasonably large.** The model looks at half resolution, so a person should fill a good part of the frame height — from the waist up, or the whole body close by. Figures only a fifth or so of the frame high come out whole but with rough edges and stray bits near them; `--ratio 0.8` clearly helps there, at the cost of speed.
- **A person dressed in the colour of the wall behind them** can come out with holes; a busy background in the person's own colours leaves fringes.
- **Hair, fast movement and fine things.** Hair ends in a soft, half-transparent edge and fine strands are lost; fast movement leaves a blurred edge with a tint of the old background; fingers, glasses, a microphone or thin straps may be lost or merged with what is next to them.
- **Whatever touches is one piece.** Two people shaking hands or hugging, or a person holding a chair, come out as one. `--split` writes one folder per *separate* figure; people who touch at any time are put together for the whole video.
- **A person out of sight for more than 6 frames** (0.2 s at 30 fps) counts as a new person when they return, and gets a new folder with `--split`.
- **Only the picture.** There is no sound and no background in the result; the audio of the source is not carried over.
- **The first few frames** — up to about a fifth of a second — may be less sure than the rest, while the model gets going: on one test clip a light shirt was blotchy for the first five frames. Check them, and trim them off if need be.
- **Flicker.** The outline may flicker a little from frame to frame. `--smooth 0.2` calms it at the cost of sharpness, and it smears fast movement.

**About the video**

- **The camera.** A still or slowly moving camera is best. `--stabilize` takes out only shake faster than SIGMA frames and needs some texture in the background to measure — a blank wall gives it nothing to go on. It corrects a shift of the whole picture only: zooming, rotation and rolling shutter are left as they are. The first and last SIGMA frames or so are less well corrected than the middle. Moving the people uncovers a transparent strip at the edge of the frame, as wide as the shake; it shows only if somebody touches that edge.
- **Sideways-stored videos** (portrait phone clips) are turned upright automatically, for whole quarter turns only.
- **HDR and log videos** are read as ordinary video; colours may look washed out. Convert with ffmpeg first if so. (10-bit video with an ordinary range comes out right.)
- **Variable frame rate** (screen recordings, some phones): the result has a constant frame rate, the average, so timing can drift a little.
- **`--only` and `--exclude` rectangles stay put** while the camera moves: with a panning camera, an object walks out of an excluded rectangle.
- **Long videos are read whole.** `--start` and `--limit` count frames and every frame is decoded; for a long video, cut out the wanted stretch with ffmpeg first.

**Machine** (measured on a MacBook Pro with an M1 Pro)

- **Speed.** About 6 frames per second at 720p — 4 with `--stabilize` and `--mov` — and about 2 at 1080p, using the Mac's GPU. A 30-second clip at 30 frames per second (900 frames) takes about 2½–4 minutes at 720p and about 6–7 minutes at 1080p. On the processor alone it was not measured; expect several times slower.
- **Disk.** For one person filling the height of the frame, each PNG is about 0.4 MB at 720p and 0.7 MB at 1080p (that 30-second clip: about 0.3 GB and 0.6 GB), and `alpha.mov` about as much again. While it runs, the tool keeps about 1.4 MB (720p) or 2.8 MB (1080p) per frame more in `frames/` — 1.2 GB and 2.5 GB for that clip — which is deleted at the end unless `--keep-frames` is given.

**Tried on**

macOS on Apple silicon, Python 3.12, with two sets of library versions: av 12.3 / torch 2.5.1 and av 19.1 / torch 2.16 (see the note in `requirements.txt`). A real H.264 recording, 720p, of one person indoors (about two thirds of the frame high), cut whole; a made-up 720p clip of two people and a wall poster with a panning, shaking camera, the same stored sideways, and the same with small figures a fifth to a third of the frame high; a 1279×719 clip; a 1080p copy of the real recording. QuickTime files (`.mov`) with H.264, with H.264 and sound, with HEVC 8-bit and 10-bit (the way phones record), with ProRes 422 HQ, and one recorded portrait and stored on its side, each over 97% in agreement with a known drawn figure. Not tried: Windows, Linux, CUDA, the processor alone, 4K, HDR (Dolby Vision or HDR10 from phones), crowds.

The matting is not bit-for-bit the same from one version of torch to the next: the outline may differ by a pixel here and there, and a thing that is not a person may be kept in one version and dropped in another.

## The model and its licence

`get_model.py` fetches [Robust Video Matting](https://github.com/PeterL1n/RobustVideoMatting) (PeterL1n), which is licensed under the [GNU GPL, version 3](https://github.com/PeterL1n/RobustVideoMatting/blob/master/LICENSE), together with its MobileNetV3 weights. This tool loads that code, so the two together form one program: **if you pass this project on, do so under the GPL-3.0 as well.** Using it to make videos is unrestricted, and the videos you make with it are yours.

## Files

```
README.md               this file, at the root of the repository
recitation-video/
  README.md             a link to the one at the root
  person_cut.py         the tool
  mattelib.py           the image logic: tidying a matte, telling people apart, measuring the camera, steadying
  selftest.py           tries that logic on made-up frames where the right answer is known
  get_model.py          fetches the model code and weights into vendor/
  requirements.txt      what to install (pip install -r requirements.txt)
  examples/night-clip/  a complete run on a real clip: the source, the result, and the pictures in this file
  .venv/                the Python environment, made as in "Quick start" (left out of git)
  vendor/               the model code and weights, about 20 MB (fetched, so left out of git)
  out/                  what the tool writes (left out of git too)
  assets/               the pictures in this file (the WeChat pay code)
```

## 支持这个项目 · Support

如果这个工具帮到了你，点一个 Star ⭐ 就是最简单的支持；如果它为你省下了时间，也欢迎请作者喝杯咖啡 ☕。你的打赏是我继续维护它的动力。

If this tool saved you some time, a star is the simplest thanks, and a small tip keeps it going.

<p align="center">
  <a href="recitation-video/assets/wechat-pay.jpg"><img src="recitation-video/assets/wechat-pay.jpg" width="300" alt="微信赞赏码：请我喝咖啡"></a><br>
  <sub>微信赞赏码 · WeChat&nbsp;Pay</sub>
</p>

## Star History

[![Stars over time](https://api.star-history.com/svg?repos=jcdby/recitation-video&type=Date)](https://star-history.com/#jcdby/recitation-video&Date)
