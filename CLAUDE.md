# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

**TinyP** — intended as a lightweight **pruning** module for PyTorch models. Upstream:
`github.com/diesimo-ai/TinyP`.

## Status: not started

The repository contains `README.md`, `references/`, and `resources/` — **no implementation, no
dependency manifest, no tests.** The README is an overview sentence plus links. Any work here begins
from nothing.

## The intended source material

The README points at **MIT 6.5940 (TinyML and Efficient Deep Learning Computing), Lecture 3 on
pruning** — notes, slides, and `Lab1.ipynb` from the author's `MIT-6.5940-Notes-Labs` repo. That lab
is the reference implementation to work from; read it before designing an API.

## Place in the family

TinyP is the pruning member of the author's model-compression set, and the others are further along —
follow their conventions rather than inventing new ones:

- `../TinyQ` — quantization. **The most mature; the closest model for how a `Tiny*` module is
  structured**, and it has its own `CLAUDE.md`.
- `../Quantizer.old` — TinyQ's predecessor.
- `../TinyMLC`, `../TinyKernel`, `../TinyRuntime` — the compiler/runtime toolchain, all scaffolds.

Pruning and quantization compose in practice (prune, then quantize), so an API that mirrors TinyQ's
`Quantizer` facade — load model → set method → apply → return model — would let the two be chained.
