# TinyP Roadmap

Pruning is defined by three choices: **which** weights to remove (criterion), **what
structure** the removal has (granularity), and **when** to remove them (schedule). Almost
everything below is a new option along one of those axes — plus the benchmarking needed to
tell which combination is actually worth using on a given target.

Ordered roughly by leverage, not by difficulty.

## Phase 1 — Current Focus

- [x] Fine-grained magnitude pruning (`|W|`), per-layer and global scope
- [x] Structured channel pruning with physical tensor removal
- [x] Frobenius-norm channel ranking and sorting
- [x] Conv-chain resolver that refuses topologies it cannot handle safely
- [x] Sparsity-aware fine-tuning (masks re-asserted after every optimizer step)
- [x] Per-layer sensitivity scan
- [x] Benchmarking: sparsity, MACs, latency, dense and nonzero-counted size
- [ ] Documentation and worked examples beyond VGG-CIFAR10
- [ ] Sparsity/accuracy Pareto plots from the sensitivity scan

## Phase 2 — Criteria (*which* weights to remove)

Magnitude is the cheapest useful signal, not the best one. Each of these is a drop-in
replacement for the importance function.

- [ ] **Taylor / first-order saliency** — `|∂L/∂w · w|`, the estimated loss change from
      removing a weight. Catches small weights with large gradients, which magnitude
      misses entirely.
- [ ] **Second-order saliency** — Optimal Brain Damage / Optimal Brain Surgeon, with a
      Fisher or K-FAC approximation to keep the Hessian tractable.
- [ ] **Scaling-based** — prune channels by their BatchNorm scaling factor `γ`
      (Network Slimming). Nearly free, since the signal already exists in the model.
- [ ] **Activation-based** — average percentage of zeros (APoZ), and channel selection by
      reconstruction error on a calibration batch.
- [ ] **Regression-based channel selection** — LASSO regression over channel outputs to
      minimise reconstruction error layer by layer.
- [ ] **Calibration-based, no backprop** — `|W| × ‖activation‖` (Wanda-style) and
      Hessian-based one-shot reconstruction (SparseGPT-style). These matter for models too
      large to fine-tune, where the entire "prune then retrain" loop is unavailable.
- [ ] **Movement pruning** — importance from how weights move during fine-tuning rather
      than their final magnitude; stronger in transfer-learning regimes.

## Phase 3 — Granularity (*what structure* the sparsity has)

Granularity is what decides whether sparsity turns into speed. Ordered from most flexible
to most hardware-friendly.

- [ ] **Dependency-graph structured pruning** — a `torch.fx` channel-dependency resolver so
      residual, grouped/depthwise and branching architectures (ResNet, MobileNet, EfficientNet)
      can be structurally pruned instead of refused. The single highest-value item here.
- [ ] **N:M semi-structured sparsity** — 2:4 and 4:8 patterns, which map directly onto
      hardware with sparse tensor-core support and give a guaranteed speedup rather than a
      theoretical one.
- [ ] **Block-wise sparsity** — prune regular tiles (4×4, 8×8) as the compromise between
      unstructured compression and the regularity a kernel can exploit.
- [ ] **Vector and kernel-level pruning** — intermediate granularities between element and
      channel, matched to a target's vector width.
- [ ] **Transformer-specific structure**
  - [ ] Attention-head pruning
  - [ ] FFN intermediate-dimension (neuron) pruning
  - [ ] Embedding and vocabulary pruning
- [ ] **Depth pruning** — dropping whole blocks or layers, the coarsest granularity and
      often the most effective per unit of accuracy lost.

## Phase 4 — Schedules and ratio selection (*when*, and *how much per layer*)

- [ ] **Iterative pruning** — prune a fraction, fine-tune, repeat. One-shot pruning is hard
      to recover from; gradual removal consistently reaches higher sparsity at equal accuracy.
- [ ] **Gradual sparsity schedules** — cubic ramp from initial to final sparsity across
      training steps (Zhu & Gupta), rather than a single cut.
- [ ] **Lottery Ticket Hypothesis** — iterative magnitude pruning with surviving weights
      rewound to their original initialisation, plus late-rewinding variants.
- [ ] **Dynamic sparse training** — let the connectivity pattern change during training
      (RigL, SET): prune and regrow, so a bad early removal is recoverable.
- [ ] **Automatic ratio selection**
  - [ ] Latency-guided, using a measured lookup table per layer rather than MAC counts
  - [ ] Reinforcement-learning search over per-layer ratios (AMC-style)
  - [ ] Evolutionary / one-shot search over sparsity configurations
- [ ] **Global adaptive allocation** — solve for per-layer ratios under a whole-model budget
      (target MACs, target latency, target size) instead of asking the user for a number.

## Phase 5 — Benchmarking and evaluation

Every method above claims a trade-off. This phase is about measuring them on equal footing
instead of taking the claim.

- [ ] **Sweep harness** — run the full criterion × granularity × sparsity grid and emit one
      comparable result table, so methods are ranked on evidence rather than reputation.
- [ ] **Pareto frontier reporting** — accuracy against MACs, latency, and on-disk size;
      the frontier is the real output of a pruning study, not a single configuration.
- [ ] **Cross-target latency** — measure on more than one backend (x86 CPU, ARM, GPU), since
      the ranking of methods changes with the kernel that runs them.
- [ ] **Reproducible result cards** — every published number carries its hardware, software
      versions, seed and command, the way `docs/results.md` already does.
- [ ] **Accuracy-recovery budget** — report accuracy at a fixed fine-tuning budget, since
      "recovers with enough retraining" hides a large and unequal cost.
- [ ] **Visualisation** — weight distributions before/after, per-layer sensitivity curves,
      and channel-importance histograms.
- [ ] **Regression benchmarking in CI** — fail when a change moves a published number.

## Phase 6 — Deployment and composition

Sparsity that never leaves the training script is not a saving. This phase turns pruning
results into artifacts something else can consume.

- [ ] **Sparse storage formats** — bitmask + packed values, CSR/CSC, and blocked formats,
      so unstructured sparsity becomes a real file-size reduction. Measured today: dense
      35.24 MB, CSR 17.67 MB, bitmask 4.68 MB, against a 9.95× theoretical ceiling.
- [ ] **Export paths** — ONNX and TorchScript for structurally pruned models, plus a
      documented format for sparse weights that a downstream runtime can read.
- [ ] **Compose with quantization** — chain into
      [TinyQ](https://github.com/diesimo-ai/TinyQ) for the full Deep Compression pipeline
      (prune → quantize → entropy-code), and measure the combined result rather than
      assuming the gains multiply.
- [ ] **Sparse kernel evaluation** — check whether an available sparse backend actually
      beats dense at a given sparsity, and report the crossover point honestly.
- [ ] **Model coverage** — extend past CNNs to ViT, small language models and audio models;
      see [awesome-smol](https://github.com/afondiel/awesome-smol).

## Future Considerations

- [ ] Pruning-aware architecture design: train models that prune well, rather than pruning
      whatever exists
- [ ] Joint search over sparsity and architecture
- [ ] Distillation from the dense model during recovery fine-tuning
- [ ] Multi-objective optimisation across accuracy, latency, size and energy
- [ ] Per-target automatic configuration: given a device and a budget, pick criterion,
      granularity and ratios without user input

---

## Contributing

The unchecked items are open. Good entry points are the criteria in Phase 2 — each is a
self-contained importance function that slots into the existing `Pruner`, with the
benchmark harness already in place to prove whether it helps.

If it is your first time contributing to this project, please read the
[Contributing Guidelines](CONTRIBUTING.md) — in particular the rule that every change ships
with a test, and the note on reporting honestly when a method does not deliver a speedup.

## Reference

TinyP is built from [MIT 6.5940: TinyML and Efficient Deep Learning Computing](https://hanlab.mit.edu/courses).
Lecture notes and labs: [MIT-6.5940-Notes-Labs](https://github.com/afondiel/MIT-6.5940-Notes-Labs).
