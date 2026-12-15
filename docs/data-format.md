# Label and data formats (what I found)

## A. What the hackathon intended: CVAT-style XML (not downloadable without credentials)

Inferred from reading `utils/xml_loader.py`, `utils/xml2coco.py` and `dataloader/*.py` in this repo. I could not
download these files, so this is the format the *code* expects, not something I inspected on real files.

* One `<video>.xml` per video in `data/xmls/{train,test}/`, frames as PNG in `data/gtea_png/png/{train,test}/<video>/`.
* Root has one `<image id=... name=... width=... height=...>` element **per hand per frame**: the two elements with the
  same `id` are the left and right hand. Ids are either integers or `frame_<n>`; the loader handles both.
* Inside each `<image>`: one or more `<box label xtl ytl xbr ybr>` with attributes `hand_type` (`left`/`right`) and
  `action` (a verb), and `<polyline label points="x,y;x,y;...">` elements (finger keypoints; the config lists 21 hand
  landmarks: WRIST, THUMB_*, INDEX_*, ...).
* Frames with fewer than two hands annotated are skipped by the loader.
* Class list (`dataloader/dataset.yml`, `action_mapping`): take, open, pour, close, shake, scoop, stir, put, fold,
  spread, background (11 ids, 0-10).

## B. What I actually used: the MS-TCN GTEA package (public)

Source: Hugging Face `dinggd/gtea` (`gtea.zip`, 356,669,550 bytes), same content as Zenodo record 3625992.

```
gtea/
  Videos/<video>.mp4          28 videos, 720x404, 15 fps (not the PNG frames of the hackathon)
  features/<video>.npy        float32 (2048, T): per-frame I3D features (T == #frames)
  groundTruth/<video>.txt     one verb name per line, one line per frame
  mapping.txt                 "<id> <name>", ids 0-10, background = 10
  splits/{train,test}.split{1..4}.bundle    "<video>.txt" per line
```

Verified facts (from `python main.py prepare`):

* 28 videos, 31,225 frames in total, 634-2,009 frames per video; video frames == label lines == feature columns for all 28.
* Video names are `S<subject>_<Activity>_C<take>`: 4 subjects x 7 activities (Cheese, CofHoney, Coffee, Hotdog,
  Pealate, Peanut, Tea).
* Each split holds out one subject: 7 test videos, 21 training videos; every video is a test video exactly once.
* Class balance (frames): background 6,937; take 5,053; pour 4,864; open 3,356; put 2,496; spread 2,034; close 2,032;
  scoop 1,637; stir 1,292; shake 1,258; fold 266. *Fold* is rare, which matters for per-class results.
* `mapping.txt` lists ids in the same order as the fork's `action_mapping`, so the two are interchangeable.
* The 2048-d I3D feature is the usual MS-TCN concatenation of an RGB stream and a flow stream (1024 + 1024). I
  treat channels 0-1023 as RGB and 1024-2047 as flow for the stream ablation; the package does not document the
  order, so the ablation results are consistent with that assumption (flow-only is clearly better than RGB-only
  for action boundaries, which would be odd if the halves were mislabelled) but I did not verify it independently.
