# Quality comparison

The service should be judged against the supplied `images/test_images` set.

Run:

```sh
pytest -q
scripts/evaluate-test-images.py
```

Expected behavior:

- `02`, `04`, `06`, `12`, and `14` reject because the bottle is held, boxed, or obstructed.
- The remaining examples return transparent PNGs containing only the main bottle.

Inspect:

- Bottle shoulders and neck taper.
- Transparent glass edges.
- Label boundaries.
- Bottle base.
- Any leaked table, prop, hand, box, plant, or nearby bottle content.

The current approach is U2Net plus bottle-shape gating. The most useful next improvement is a bottle-specific segmentation model; more hand-tuned color rules are unlikely to scale.
