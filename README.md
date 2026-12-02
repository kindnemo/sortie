<!-- prettier-ignore -->
<div align="center">

# Sortie

*Content-aware download sorter that runs entirely on your machine.*

![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1_CPU-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-early_development-orange?style=flat-square)

⭐ If you like this project, star it on GitHub — it helps a lot!

[Overview](#overview) • [Features](#features) • [How it works](#how-it-works) • [Getting started](#getting-started) • [Status](#status) • [Resources](#resources)

</div>

Sortie watches your Downloads folder and files every new download into the right place. Extension rules handle the obvious cases, and a local [CLIP](https://huggingface.co/openai/clip-vit-base-patch16) model looks at what an image actually contains to pick a subfolder: meme, landscape, screenshot, and so on. No cloud calls, no training data, no accounts.

| Download | Lands in | Decided by |
| --- | --- | --- |
| `setup.exe` | `Apps/` | extension |
| `backup.zip` | `Archives/` | extension (never opened or extracted) |
| `reaction.gif` | `Images/GIFs/` | extension |
| `IMG_2041.jpg` | `Images/Landscapes/` | CLIP |
| `blurry-thing.jpg` | `Images/Needs review/` | CLIP, confidence below threshold |
| an identical copy of a file you already have | `Duplicates/` | content hash |

> [!WARNING]
> Sortie is in early development and **moves files out of the watched folder**. Try it on a throwaway folder first. Every move is recorded in a local SQLite log, so you can always find where a file went.

## Features

- **Content-aware, zero-shot**: categories are plain-text descriptions compared against the image with CLIP. Adding a category means editing a YAML file, not retraining anything.
- **Extension first, AI second**: rules decide the top-level folder (and obvious subfolders like GIFs). CLIP only refines files the rules leave undecided.
- **Review instead of guessing**: when confidence is below the threshold, the file goes to `<Category>/Needs review/` rather than a wrong subfolder.
- **Safe moves**: same-name collisions keep both files (never overwrite), and identical content is detected by hash.
- **Move log**: SQLite record of origin, destination, category chain, confidence, and file hash for every move.
- **Private by design**: files never leave your machine. The only network call is the one-time model download from Hugging Face Hub.

## How it works

```mermaid
flowchart LR
    A[New file in watched folder] --> B{Duplicate?}
    B -- yes --> C[Duplicates/]
    B -- no --> D[Extension rules]
    D --> E{Subfolder decided?}
    E -- yes --> H[Move to category folder]
    E -- no --> F[CLIP zero-shot classification]
    F --> G{Confidence above threshold?}
    G -- yes --> H
    G -- no --> I[Needs review/]
    H --> J[(SQLite move log)]
    I --> J
```

1. [`watchdog`](https://github.com/gorakhargosh/watchdog) reports a new file in the watched folder.
2. The file's content hash is checked against previous moves to catch duplicates.
3. Extension rules pick the top-level category (`Images`, `Documents`, `Apps`, `Archives`...), and a few extension-specific subfolders (`.gif`, `.svg`, RAW formats).
4. For files still undecided, CLIP embeds the image and the category descriptions into the same space and picks the closest match.
5. The file is moved and the move is logged.

> [!NOTE]
> Confidence is the **raw cosine similarity** between the image and the category prompt, not a softmax. CLIP scores for genuine matches usually sit around 0.2–0.35, not near 1.0, so thresholds need to be set on that scale. The current default (`0.22`) is a development placeholder pending calibration on real files.

## Getting started

### Prerequisites

- Python 3.10+
- Git
- Internet access on first run, to download the CLIP weights (a few hundred MB, cached afterwards)

### Install

```bash
git clone https://github.com/kindnemo/sortie.git
cd sortie

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

To enable content-aware classification, also install the CPU-only PyTorch build and the AI dependencies:

```bash
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-ai.txt
```

> [!TIP]
> PyTorch is pinned to 2.7.1 on purpose: a well-exercised release beats whatever is newest on a fresh install.

### Run

```bash
python -m sortie.services.watcher
```

Then download or drop an image into the watched folder and watch it get sorted.

> [!NOTE]
> The watched folder is currently a hard-coded development default in the watcher. Choosing it from a settings screen is planned.

### Run the tests

```bash
pytest
```

The tests use a fake embedding backend, so they run without downloading any model.

> [!IMPORTANT]
> With both models loaded, PyTorch uses roughly 1.5–2 GB of RAM (measured on early builds). Most of that is the framework, not the models. Reducing it with ONNX Runtime and quantization is planned for later.

## Project structure

```text
sortie/
  core/
    content_classifier/
      clip_model.py     # CLIP backend: encode_texts / encode_image
      image.py          # image subfolder classification
      dispatch.py       # classify_content: single entry point
    ...                 # category tree, move log, hashing
  services/
    watcher.py          # filesystem watcher and sorting pipeline
tests/                  # pytest suite with shared fakes in conftest.py
```

## Design decisions

| Decision | Why |
| --- | --- |
| **ViT-B/16** for images, **all-MiniLM-L12-v2** for documents | Chosen from Colab benchmarks: B/16 clearly beat B/32, while larger text models weren't worth their cost |
| Raw cosine similarity for confidence | Softmax over a handful of candidates collapsed and made thresholds unreliable |
| Archives routed by extension only | Peeking inside is still just a guess, and auto-extraction opens up zip-slip and zip-bomb risks |
| No `General` document subcategory | Ambiguity is a category-definition problem; the review threshold handles it better than a catch-all |
| Optimize last | Make it work, then make it better: ONNX comes after the features stabilize |

## Status

- [x] Extension-based sorting with `watchdog`
- [x] Duplicate detection, collision handling, and SQLite move log
- [x] CLIP zero-shot image subfolder classification with a review folder
- [ ] Threshold calibration on real files
- [ ] Document classification (text extraction + sentence embeddings)
- [ ] OCR fallback for scanned PDFs
- [ ] Undo for recent moves
- [ ] Local web GUI (FastAPI)
- [ ] Semantic search by description (reuses the stored embeddings)
- [ ] Packaging with PyInstaller
- [ ] ONNX export and quantization to cut memory use

## Resources

- [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [`openai/clip-vit-base-patch16`](https://huggingface.co/openai/clip-vit-base-patch16) on Hugging Face
- [`sentence-transformers/all-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L12-v2) on Hugging Face
- [watchdog](https://github.com/gorakhargosh/watchdog) for filesystem events
