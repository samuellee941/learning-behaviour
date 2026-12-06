# learning-behaviour

How do the parts of a small language model converge during training — and does *when* and *how* a part learns say anything about *what* it ends up doing?

## Question

Empirical training behaviour (ie. earliness of convergence, jitter, frequency of "usage" → change?) may hint at the role of a particular neuron and more specifically, formal groups of neurons (ie. layers, components, read/write, direction).

Just by observing trends of learning across different groups, can we develop some intuition of how neurons are converging to structure; and thus, by reverse-engineering direction-word triggers and observing the time series alongside learning phases, reason with how a LM forms and what it forms into.

A "direction" is defined by how the network reads and writes it. For a reader (Q/K/V, FFN-in, the unembedding), each row is a query direction, and together the rows span the reader's subspace — anything orthogonal to it is invisible to the reader. Within that subspace, the SVD tells you the "weighted influence" of each direction: the reader's effective subspace. (A whole matrix spans all 512 dimensions, so invisibility is mostly graded; it is exact only per attention head, which reads 32.) Writers (embedding, attention output, FFN-out) are read the same way, through the directions they write into. None of these directions have to be directly convertible to human-understandable prose — they just indicate the informational direction(s) relevant for the reader's role. The SVDs are taken at every snapshot, so neurons and directions are always evaluated against the *current* importance, and we can watch that importance change.

An SVD gives at most 512 orthogonal directions, but the residual stream can hold more independent "traits" than that, each with its magnitude along its direction as the indicator of the trait — superposition: traits packed in at rough angles, which works because only a few are active at once (at the cost of some approximation and overlap). The weights already carry such overcomplete sets (the unembedding's 10,000 token rows; each FFN's 1,344 neurons). For the residual stream itself, a sparse autoencoder trained on the final snapshot recovers the traits, and their movement over training is approximated through the per-snapshot SVDs: how strongly each reader reads, and each writer writes, each final trait. Basis directions (single coordinates) are the first pass.

This first pass is characterisation, judged two ways: **consistency** (does a direction behave the same in every tensor that reads or writes it?) and **prediction** (does something measured independently of its training dynamics — how often it fires, whether the unembedding reads it, what removing it costs — predict how it learns?).

## Hypotheses

**H1: Direction will be the most important separator.** If we split by direction, we should be able to observe the trends (H2–H4) within directions. My intuition is that each direction has a different role in the network (learned). Subsequently, based on the role (and frequency of the role's "trigger"), convergence will occur at different times for different directions.

- *Test (consistency).* Shared directions: the final autoencoder's traits (and basis directions, as a first pass). For each, its importance to every tensor that reads or writes it, at every snapshot, and the convergence time of that trajectory. Prediction: direction explains more of the variance in convergence time than layer, component or read/write — and more than two controls: shuffled directions, and the same analysis in a randomly rotated basis.
- *Test (prediction).* Spearman correlation of a direction's convergence time with its firing frequency, its unembedding visibility (H4) and its ablation cost.
- *Falsified if* direction explains no more than the controls in every confirmatory run.

**H2: Base layers will "converge" first** — as they define the "what's next", then progressive layers will be able to converge, conditional on the prior layer converging. This would be vastly helpful for thinking about components/layers as "maximise (useful) expressive capability with respect to what I'm given" — I wonder if this relationship goes both ways (could a component need more expressiveness sent up, thus tuning the weights below?).

- *Test (order).* Median convergence time per block, by depth. Prediction: increases from block 0 to block 3. The embedding → unembedding direct path learns bigram statistics early, so both ends may settle first (a U shape); the test allows for it. Cf. bottom-up convergence in Raghu et al. (2017).
- *Not tested here.* "Conditional on" and "both ways" are claims about dependence, which timing alone can't establish — Stage B.
- *Falsified if* there's no depth ordering, or the reverse, in the confirmatory runs.

**H3: Frequent subjects → selected direction (via reverse-engineering + what is triggered the most?) will converge earlier** — become an early deep structure — then, less frequent subjects will only be able to learn their place with respect to the more core/deeper structure.

- *Test (frequency).* Token rows have a known frequency (count in the training data), so no reverse-engineering is needed: Spearman(log frequency, convergence time) for embedding rows and for unembedding rows; prediction negative. Every unembedding row gets gradient on every step, so a frequency effect there isn't just update count. For superposed traits, firing frequency stands in for subject frequency. Cf. Chang & Bergen (2022); Belrose et al. (2024).
- *Test (anchoring).* Express each token's embedding relative to the most frequent tokens (its cosine profile to the top-K). Prediction: rare tokens' profiles stabilise only after the frequent tokens themselves have converged.
- *Falsified if* the correlation is ≥ 0, or there's no lag.

**H4: Some directions don't contribute to the unembedding** — "dark directions/subspaces" in the unembedding layer, which allow for information-transfer between transformer layers (that don't directly contribute to a residual stream's prose-meaning). The unembedding-relevant directions would then be "prose-directions", universal across the network (word details), whereas the rest are "communication-directions" — layer-to-layer channels with different "meaning" between each layer.

- Strictly, every direction reaches some logit: the effective unembedding W_U·diag(g) (g = the final RMSNorm's per-axis gain) has 10,000 rows and 512 columns, and in practice full rank. So "doesn't contribute" is graded: its SVD ranks directions by how strongly the unembedding reads them; the strongest are the prose-directions, and the weakest span a "dark" subspace. Cf. Cancedda (2024).
- *Communication-directions.* What block L writes reaches block L′ through the product W_read(L′)·W_write(L) — "virtual weights" (Elhage et al. 2021). Its singular directions are the directions L writes that L′ reads.
- *Test.* Overlap (principal angles) between communication-directions and the dark subspace, against random subspaces of the same size; and each block's share of read and write weight inside the dark subspace (random baseline: k/512 for a k-dimensional subspace). Prediction: communication-directions sit disproportionately in the dark subspace; middle blocks over-represented; the last block's writes under-represented. At every snapshot: when the split forms.
- *Competing explanation.* Dark directions can instead control confidence: writing into them inflates the residual's size, which the final RMSNorm divides out, shrinking every logit (Stolfo et al. 2024). Communication predicts later blocks read the dark writes; confidence control predicts nothing does.
- *Falsified if* the spectrum is flat (no dark subspace), or communication-directions and dark shares match the random baselines in every block.

## More queries (no hypotheses)

1. Can we reverse-engineer directions to words and get some intuition of what (in prose) is early-convergence, frequent learning, etc.? Unembedding directions can be read straight from the weights (the tokens each one promotes); other directions and superposed traits through the validation text that most activates them.
2. Will observing the learning curve (loss) tell us something? — ie. at a phase change, do we see similar/relevant trends in our weight-graphs; will we be able to point at phases of learning and make inference? Grokking itself isn't expected (one pass over the data, nothing to memorise first); the anchor is induction-head formation (Olsson et al. 2022), tracked by an induction score. Phase changes in the loss (overall, and by token-frequency bucket) are tested for alignment with group-level statistics against circularly shifted nulls. Cf. Hoogland et al. (2024).
3. Superposed directions are formulated through training — so prior, they were different. At what point are they "set"? Two clocks: when a direction's meaning stops changing (what fires it), and when its geometry stops moving. Here: the final traits, tracked through the per-snapshot SVDs (when each reader starts reading, and each writer writing, each one), and each reader's effective subspace against its own final version (principal angles) — when it stops rotating. Tracing traits that form and dissolve along the way is Stage C.

## Agenda

- **A — characterisation (this experiment).** H1–H4 and queries 1–3 (3 partly), over a 2×2 of seeds.
- **B — layer dependence (later).** Re-run, except initialise the bottom block AT what it would've learned — so it already "knows" its part. Does it stay the same while the layers above go where we'd expect, OR do the layers above adjust it (adjustment goes both ways)? And does that give better loss (the layer above tunes the one below for more detail) or similar loss (it just re-tunes out of "character")? Frozen vs trainable arms separate the two; the reverse (top block pre-set) tests downward dependence. Cf. Yosinski et al. (2014).
- **C — superposition through training (later).** Sparse autoencoders per checkpoint, or one crosscoder across checkpoints (Lindsey et al. 2024), to answer query 3 properly.

## Setup

- **Model.** CS336 Assignment 1 (TinyStories) transformer: vocab 10,000 (BPE trained on TinyStories), context 256, d_model 512, 4 layers, 16 heads (d_head 32), SwiGLU FFN (d_ff 1,344), RoPE (Θ = 10,000), pre-RMSNorm, untied embeddings. 22,696,448 parameters in 39 tensors: 21 read (Q, K, V, FFN-in w1/w3, unembedding), 9 write (embedding, attention output, FFN-out w2), 9 norm gains.
- **Data.** TinyStories V2 (GPT-4 subset), one pass.
- **Training.** 10,000 steps × batch 128 × 256 tokens = 327.68M tokens. AdamW (β = 0.9, 0.95; ε = 1e-8; weight decay 0.1 on matrices), gradient clipping at 1.0, learning rate warmed up over 400 steps to 2e-3, cosine decay to 2e-4.
- **Runs.** 2 initialisation seeds × 2 data-order seeds. `i0_d0` is the pilot (exploratory: definitions, thresholds and analysis code are tuned on it). `i0_d1`, `i1_d0`, `i1_d1` are confirmatory: definitions and analysis code are frozen and committed before they're analysed.
- **Determinism.** fp32, TF32 off, deterministic kernels: a run is bitwise reproducible, so raw recordings are cleared between runs and regenerated if needed.
- **Code.** Model and training loop vendored unchanged from `samuellee941/transformer-from-scratch` (commit 34e83d3) into `tinylm/`; recording in `lb/`. Hardware: 1× A100 40GB.

## Measurements

**Recorded during training.**

- Snapshots of all weights: step 0, every 10 steps to 5,000, every 20 to 10,000 (751 snapshots, 68 GB).
- Per step, per tensor: norms of g, u and Δθ; spark counts.
- Per step, a fixed sample of 19,968 weights (512 per tensor): θ, g, u, Δθ.
- Per weight, totals every 1,000 steps: Σ|Δθ|, Σ|g|, spark count.
- Every 100 steps: loss on fixed validation batches; induction score.

**Definitions.**

- *g*: raw gradient, before clipping. *u*: the AdamW update without weight decay, √(1−β₂ᵗ)/(1−β₁ᵗ) · m/(√v + ε). *Δθ*: actual change, θₜ − θₜ₋₁. "Usage" is measured with u, since weight decay moves every weight on every step.
- *Convergence time*: first step after which a unit stays within a threshold of its final value — by distance (relative to its starting distance) and, for vectors, by angle. Thresholds fixed on the pilot.
- *Jitter*: mean step size, |u| divided by the learning rate (the cosine schedule otherwise shrinks every late step).
- *Spark*: |Δθ| > 3 × that weight's running RMS of Δθ (EMA, β = 0.99), counted after step 100. Provisional; fixed on the pilot.
- *Effective reader / writer*: W·diag(g), with g the gain of the RMSNorm in front of it; attention as the QK and OV products per head (W_QᵀW_K, W_O·W_V); the FFN's w1 and w3 stacked (they read jointly through the gate). A reader's directions are its row space (right singular vectors); a writer's are its column space (left singular vectors).
- *Importance* of direction d to a reader W at a snapshot: ‖W·d‖ relative to ‖W‖ — the SVD-weighted influence, Σⱼ sⱼ²(vⱼ·d)². For a writer, ‖dᵀW‖. A basis direction is d = eᵢ. Measured from the weights (capacity); weighting by what actually flows through (use) can be added later from replayed activations.
- *Row alignment*: share of a row (a neuron's or token's direction) inside its reader's current top-k singular subspace.
- *Subspace tracking*: top-k singular subspaces compared across snapshots by principal angles. Individual singular directions are matched by overlap, not by index — they swap order when singular values cross.

**Computed afterwards, from the snapshots.** SVDs of every effective reader and writer at every snapshot (751); the dark subspace and the communication-directions at every snapshot. Superposed traits: sparse autoencoders on residual-stream activations of the final snapshot (two dictionary sizes; reconstruction quality reported). Firing frequencies and top-activating text. Ablation cost per direction. Loss by token-frequency bucket over training. Token frequencies from the training data.

**Controls.** Shuffled groupings. A randomly rotated residual basis (are the axes special at all?). Heads analysed through W_QᵀW_K and W_O·W_V, which don't change when a head's internal axes are rotated.

**Inference.** Within-run statistics over many units; a confirmatory claim must hold in each confirmatory run. Runs sharing an initialisation share axis identity, so they separate effects set by initialisation from effects set by data order. Neurons aren't the same units across initialisations; comparisons there are between statistics, not neurons.

## Reproduce

```bash
uv sync
pytest
python scripts/estimate_storage.py configs/pilot.json
python -m lb.train --config configs/pilot.json --run-id pilot_i0_d0 --record true \
    --train-data <TinyStoriesV2-GPT4-train.bin> --val-data <TinyStoriesV2-GPT4-valid.bin> \
    --runs-root <runs-dir> --scratch-root <scratch-dir>
```

Data: TinyStories V2 encoded with the 10k BPE tokeniser from `transformer-from-scratch`. Other runs: `--init-seed` / `--data-seed` and a matching `--run-id`. Every config field can be overridden on the command line.

## Results

Pending: the pilot (`i0_d0`) is queued.

## Limitations

- One small model (22.7M parameters, 4 layers) on a narrow dataset (TinyStories' simple vocabulary); trends may not transfer to larger models or richer text.
- One pilot and three confirmatory runs: replication is thin.
- Superposition: a basis direction or singular direction blends many traits, which averages differences away. Differences found are real; no difference can't be read as "no trend".
- The autoencoder's traits are the sparsest explanation of the final activations, not guaranteed to be the model's own: their granularity depends on dictionary size (traits split into finer ones, or get absorbed into one another), and some traits may not be single directions at all (some sit on circles). They're fixed at the end, so traits that formed and dissolved earlier are invisible here (Stage C).
- Importance is measured from the weights (what a reader would respond to), not from use (what it does respond to on real text).
- Convergence is measured towards the final weights, which every unit reaches by construction, and the cosine schedule compresses late movement; groups are compared by rank, with steps normalised by the learning rate.
- Timing is observational: order isn't dependence (Stage B).
- Residual axes are only weakly privileged (RMSNorm's per-axis gain, Adam's per-coordinate steps); axis-level results count only where they beat the rotated-basis control.
- Individual weights inside a head aren't identifiable (rotating a head's internal axes leaves its function unchanged); heads are measured through QK/OV products.

## Log

- 2026-12-05 — Design agreed. Recording code written and independently verified (model identity, AdamW reproduction, snapshots bitwise-equal to saved weights, seed independence, storage accounting, recording on/off bitwise-identical). Pilot `i0_d0` submitted.
- 2026-12-06 — Pilot still queued (shared GPU fully allocated). Design revised: directions defined by readers' and writers' effective subspaces (SVD at every snapshot), with superposed traits from a final-snapshot sparse autoencoder tracked through them; consistency and prediction tests for H1; prose- vs communication-directions (H4) added; queries 2–3 sharpened; Stages B and C scoped.

## References

- Belrose et al. (2024). Neural Networks Learn Statistics of Increasing Complexity.
- Bricken et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning.
- Cancedda (2024). Spectral Filters, Dark Signals, and Attention Sinks.
- Chang & Bergen (2022). Word Acquisition in Neural Language Models.
- Chanin et al. (2024). A is for Absorption: Studying Feature Splitting and Absorption in Sparse Autoencoders.
- Elhage et al. (2021). A Mathematical Framework for Transformer Circuits.
- Elhage et al. (2022). Toy Models of Superposition.
- Elhage, Lasenby & Olah (2023). Privileged Bases in the Transformer Residual Stream.
- Engels et al. (2024). Not All Language Model Features Are Linear.
- Hoogland et al. (2024). The Developmental Landscape of In-Context Learning.
- Lindsey et al. (2024). Sparse Crosscoders for Cross-Layer Features and Model Diffing.
- Olshausen & Field (1997). Sparse Coding with an Overcomplete Basis Set: A Strategy Employed by V1?
- Olsson et al. (2022). In-context Learning and Induction Heads.
- Raghu et al. (2017). SVCCA: Singular Vector Canonical Correlation Analysis for Deep Learning Dynamics and Interpretability.
- Stolfo et al. (2024). Confidence Regulation Neurons in Language Models.
- Yosinski et al. (2014). How Transferable Are Features in Deep Neural Networks?
