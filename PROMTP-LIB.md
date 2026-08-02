## 2026-08-01 - Scaffold TinyP based on Clone TinyQ Codebase philosophy


```
You are an expert PyTorch engineer specializing in model optimization for edge devices. Your task is to repurpose the TinyQ project structure into a new repo called TinyP: A lightweight pruning module for PyTorch models.

TinyQ original repo: https://github.com/diesimo-ai/TinyQ
- It's a WIP but serves as the exact template: simple, offline-first, PTQ-style (post-training quantization) with core module in tinyq.py, utils.py for model loading/generation, examples.py CLI, bench.py for benchmarks.
- Key structure:
  TinyQ/
  ├── logs/          # Benchmark/training logs
  ├── models/        # Local model storage (offline, no auto-downloads)
  ├── tinyq.py       # Core Quantizer class with quantize() method supporting methods like "w8a32", "w8a16"
  ├── utils.py       # load_model(), get_generation() for HF models
  ├── examples.py    # CLI with args like --model_path, --qm, --test_inference
  ├── bench.py       # Model benchmarking (memory/latency)
  └── requirements.txt, README.md, etc.
- Style: Compact, efficient, HuggingFace model support, built-in inference testing, MIT license, roadmap section.

Now repurpose for TinyP:
- Focus: Post-training pruning (PTQ-style, magnitude-based or similar from lab) for pretrained models from PyTorch and hugging face ecosystem (language, audio, vision etc) and extensible to foundation models (see: https://github.com/afondiel/awesome-smol).
- Foundation: Refactor code from this pruning lab notebook https://github.com/afondiel/MIT-6.5940-Notes-Labs/blob/main/lab/notebooks/Lab1.ipynb (MIT 6.5940 Han Lab course https://hanlab.mit.edu/course). Extract/generalize the pruning logic (e.g., unstructured/structured pruning on conv layers, mask application, finetuning if any, eval on conv nets).
- Pruning methods: Start with "magnitude" (global/unstructured on weights), add "structured_conv" (channel-wise for convs), "lottery_ticket" stub. Sparse ratios like 0.9 (90% prune).
- Features mirror TinyQ:
  - Prune nn.Linear and nn.Conv2d layers primarily.
  - Offline-first: Load local pretrained Torch models and small/large HF open models.
  - Sparsity levels: e.g., --sparsity 0.9
  - Built-in benchmarking: Sparsity %, FLOPs reduction, accuracy drop, latency.
  - Test inference/generation post-pruning.
- Series consistency (Tiny<X>): TinyQ (quant), TinyP (prune), TinyC (compiler), TinyI (interpreter). Keep naming/docs similar. Context why i'm building these projects: /home/muntu/Work/business/diesimo/consulting/growth/Skill Growth/tracker.md mode broadly: /home/muntu/Work/business/diesimo/consulting/growth/Skill Growth.

Output a complete new repo as a ZIP or folder structure in Artifacts. Generate ALL files with full code:

1. **tinyprune.py**: Core Pruner class.
   - Init: Pruner(model)
   - prune(sparsity=0.9, method="magnitude", layer_types=["Linear", "Conv2d"])
   - Returns pruned_model with hooks/masks (permanent or forward-pass sparsity).
   - Support unstructured (mask weights=0) and structured (remove channels).
   - Base on lab notebook: Adapt conv pruning code to class, add generality.

2. **utils.py**: load_model (HF/Torchvision), get_generation/classification for testing (adapt for conv nets too).

3. **examples.py**: CLI like python examples.py --model_path ./models/resnet18 --sparsity 0.9 --method magnitude --test_inference --pruned_path ./pruned_model

4. **bench.py**: Benchmark original vs pruned: sparsity, FLOPs (torch.profiler), latency, mem.

5. **README.md**: Mirror TinyQ style: Features, Install, Quick Start (w/ ResNet18 example), CLI args, Project Structure, Roadmap (add W8A8 equiv -> grad pruning), Demo (before/after model print), Acknowledgments (cite lab/course).

6. **requirements.txt**: torch, transformers, torchvision, datasets (minimal) => uv 

7. Other: LICENSE (MIT), .gitignore, init empty dirs logs/models.

Test examples:

deep learning models: 
- CNN: we'll use the same pretrained vgg model on CIFAR10 like in the notebook to benchmark the results (now) (download locally if needed).

foundation models (later): 
- https://github.com/afondiel/awesome-smol

Ensure: PyTorch-native, no external deps beyond reqs, edge-friendly (low overhead), unit-testable. Code clean, commented, PEP8. Handle conv pruning specially from lab (e.g., filter/channel pruning).
```

- github repo: https://github.com/diesimo-ai/TinyQ
- MIT-6.5940 Notes & Labs about pruning: https://github.com/afondiel/MIT-6.5940-Notes-Labs/tree/main

TinyQ local location:/home/muntu/Work/Lab/projects/TinyQ

- Plan first before writing anycode
- workflow convetion every commit belong to the authors, do not add generated/co-author by claude code

```