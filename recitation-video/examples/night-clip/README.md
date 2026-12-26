# Example: night clip

A complete run of `person_cut.py` on a real clip, so that you can see what to expect. It is described in the repository's README, under "Example: night clip".

The source is a screen recording of a phone video — a woman walking at night along a railing, filmed hand-held — 566×284 pixels, 11.2 seconds, 320 frames. It was cut with:

```
person_cut.py examples/night-clip/source.mov --mov
```

| File | What it is |
|---|---|
| `source.mov` | the input, as it was given |
| `png/` | three of the 320 transparent frames the tool wrote (`00064`, `00191`, `00319`), 492×284 each |
| `preview.mp4` | written by the tool: the whole cut over plain grey |
| `review.jpg` | written by the tool: six frames over a checkerboard and over plain grey |
| `cut.json` | written by the tool: frames, size, where `png/` sits in the source frame, who was found |
| `compare.mp4` | the whole clip, source beside cut-out, made for the README |
| `compare.gif` | the first six seconds of that, made for the README |
| `stills.jpg` | one frame: the source, over a checkerboard, over a new background; made for the README |

To do the run yourself, from `recitation-video/`:

```
.venv/bin/python person_cut.py examples/night-clip/source.mov --mov
```

The result goes to `out/source/`. It will look the same but may not be identical: the matting differs slightly from one version of torch to the next.
