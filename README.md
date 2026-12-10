# Pixel to Program

```text
SCENE RECT RED 2 3 10 8 ELLIPSE BLUE 15 12 12 10 END
```

![Ground-truth scene rendered from the program](gallery/scene.svg)

The renderer drew the image above from that program, so it is ground truth rather than a model prediction. The learning task goes in the other direction: read the 32x32 image, produce a program, execute it, and compare the reconstructed scene. A legal output can still draw the wrong shapes, which is why parsing and reconstruction have separate scores.

## Install and generate data

```bash
python -m pip install -e .
python -m pixel_to_program demo --output artifacts/demo.json
python -m pixel_to_program dataset --directory data/generated --train 256 --dev 64 --test 64
python -m pixel_to_program evaluate --output artifacts/codec-check.json
```

These commands need only Python 3.11+ and the standard library. `demo` writes SVG, binary PPM, and a known program. The default `evaluate` checks 36 codec/renderer roundtrips and a blank baseline, and its report sets learned-model evaluation to false.

The language has rectangles and ellipses in red, blue, or green, bounded integer coordinates, and at most four shapes. Later shapes cover earlier ones. Input images use the project's strict 32x32 binary PPM format; arbitrary SVG input is not accepted.

Training sees red/blue rectangles and red/green ellipses. Development adds green rectangles, and test adds blue ellipses. The designated held-out primitive must change at least half of its own foreground pixels in the final image. Raster and program hashes rule out duplicates anywhere in the dataset, including across splits, and loading a manifest checks each image against its program. The setup tests one compositional question and says nothing about natural-image recognition.

## Training and inference

```bash
python -m pip install -e '.[train]'
python -m pixel_to_program train-system --data-dir data/generated --checkpoint artifacts/attention.pt --epochs 10
python -m pixel_to_program evaluate-system --data-dir data/generated --checkpoint artifacts/attention.pt --beam-size 4
python -m pixel_to_program predict-system --checkpoint artifacts/attention.pt --image artifacts/demo/scene.ppm --beam-size 4
```

`train-system` uses spatial patches, learned row/column positions, a visual Transformer encoder, and a causal program decoder with cross attention. `--architecture cnn_gru` switches to the CNN/GRU comparator, which uses the same optimizer, data order, loss, and search interfaces. The two models are not parameter matched, and their regularization differs.

```mermaid
flowchart TD
    P[Scene programs] --> R[Renderer and paired RGB data]
    R --> M[Validated split manifests]
    M --> E[Spatial patch encoder or CNN comparator]
    E --> V[Visual memory]
    V --> D[Causal program decoder]
    D --> B[Likelihood beam search and optional grammar]
    B --> X[Parse and render the prediction]
    X --> S[Raster color primitive and held-out scores]
    D --> C[Atomic latest and best weights with optimizer and RNG state]
```

Training uses AdamW, gradient clipping, warmup/cosine scheduling, optional label smoothing, and token-weighted development NLL. One checkpoint file, written atomically, holds both the latest state for resuming and the best development weights for inference. Resuming restores optimizer and schedule progress plus the Python and Torch RNG state. It refuses to continue if the dataset or configuration has changed. A regression test compares uninterrupted and resumed weights with dropout enabled. It has been run on CPU only; GPU determinism is not claimed.

Inference encodes the image once, batches beam prefixes, and keeps the original model likelihood after grammar filtering. Search keeps completed hypotheses in an archive. With a beam width of one, search is ordinary greedy decoding. Grammar masks track field types, shape count, geometry bounds, and EOS placement; a program that passes them can still describe a scene that does not match the input.

## Short-run results and how to read them

The [paired short run](gallery/attention-ablation.json) used 16 training, four development, and four test scenes, with two seeds and two epochs per architecture. Both models produced 8/8 grammar-valid constrained greedy outputs but 0/8 exact raster matches. The denominator of eight is four test scenes scored under two seeds, so it covers only four distinct scenes. The Transformer's development NLL was worse than the CNN/GRU's in that run. [The recorded experiment](reference/spatial-attention-results.md) gives parameter counts and the full ablation conditions.

Use validity, exact raster match, foreground IoU, RGB error, and primitive extraction together. Wrong colors can leave foreground IoU unchanged. Invalid predictions keep their raw token IDs and errors; the code never replaces them with ground-truth programs. The legacy `train`/`evaluate-model` commands remain available for the original CNN/GRU baseline.

## Finding the implementation

- `src/pixel_to_program/scene.py` and `data.py`: scene language, rendering, visibility and split validation.
- `src/pixel_to_program/attention_model.py`, `attention_training.py`, and `attention_inference.py`: neural path and resumable optimization.
- `src/pixel_to_program/search.py`: likelihood search and completion handling.
- `gallery/`: source scene and recorded outputs.
- `reference/attention-and-search.md`: equations, state, complexity, and checkpoint behavior.
- `tools/probe_rendering_contract.py`: selected regressions checked in temporary copies.

Run `RUN_ML_SMOKE=1 PYTHONPATH=src python -m unittest discover -s tests -v` with Torch installed. `python tools/check_vision.py --require-lint --wheel` also checks packaging. [Rendering defects](reference/rendering-defects.md), [training notes](reference/training-runs.md), and [the check history](reference/check-history.md) document the evidence. The repo does not include a pretrained VLM or a useful held-out reconstruction score.
