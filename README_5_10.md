# Burn Learn-by-Coding Guide — Batch 2 (Cards 06–10)

The second batch of five self-contained Rust source files that teach the **Burn**
deep-learning framework (`burn` 0.22) by reading code. Each file is a complete technical
card following the same 9-section structure as batch 1 (ELI5 → why it matters → mental
model → 3 scenarios → step-by-step walkthrough → 3 exercises with solutions → pitfalls →
cheat sheet → what's next). The documentation lives **inside the `.rs` files as comments**
so the explanation and the code never drift apart.

This batch covers the **model-building primitives**: layers, regularization, and the
classification loss. Together with [batch 1](../burn-guide/) (installation → workflow →
training → custom loop → Module derive), it gives a beginner a complete path from "what
is Burn?" to "I can build and train a CNN classifier from scratch."

## Files

| # | File | Card title | Skill |
|---|---|---|---|
| 6 | [06_burn_linear_layer_configuration.rs](06_burn_linear_layer_configuration.rs) | Burn Linear Layer Configuration | Beginner |
| 7 | [07_burn_conv2d_layer.rs](07_burn_conv2d_layer.rs) | Burn Conv2d Layer | Beginner |
| 8 | [08_burn_maxpool2d_layer.rs](08_burn_maxpool2d_layer.rs) | Burn MaxPool2d Layer | Beginner |
| 9 | [09_burn_dropout_layer.rs](09_burn_dropout_layer.rs) | Burn Dropout Layer | Beginner |
| 10 | [10_burn_cross_entropy_loss.rs](10_burn_cross_entropy_loss.rs) | Burn Cross-Entropy Loss | Beginner |

## How the files are structured

Every card has two layers (identical convention to batch 1):

1. **Documentation** — a long `//!` module doc-comment at the top containing all 9
   sections of the learn-by-coding template, with embedded fenced code blocks and
   collapsible `<details>` hints/solutions.
2. **Runnable Rust** — two kinds of code:
   - **Burn-specific examples** live inside `#[cfg(any())] mod ...` blocks. The
     `#[cfg(any())]` attribute means "compile this only if `any()` is true" — and
     `any()` with no args is always false. So these modules are **parsed but never
     compiled**, letting the whole file pass `rustc` without the `burn` crate installed.
     To run one, copy its body into a real Burn project's `src/main.rs`.
   - A **standalone pure-Rust `fn main()`** at the bottom of each file that prints
     simulated/verified output. Critically, each `main()` recomputes the math the card
     describes — parameter counts, conv output shapes, dropout survival rates,
     cross-entropy values — so the printed numbers match Burn's behavior exactly:
     - Card 06: `Linear` param counts (`d_in·d_out + bias`)
     - Card 07: `Conv2d` param counts + output spatial dims (`(H+2p-d(k-1)-1)/s+1`)
     - Card 08: `MaxPool2d` output dims + the zero-param fact + odd-dim drop warning
     - Card 09: dropout survival rates + inverted-dropout scaling (via a real LCG)
     - Card 10: cross-entropy values via log-sum-exp, plus the `softmax − onehot` gradient

## Verifying the files

### Quick parse-check (no Burn needed)

```bash
# Verify each card is valid Rust (syntax only):
for f in 0*_*.rs; do
  rustc --edition 2021 --crate-type lib --emit=metadata "$f" -o /tmp/check.rmeta && echo "OK: $f"
done
```

Expected: every file prints `OK:`. The only warning is `function main is never used`
because we compile in `lib` mode; that warning disappears when you build as a binary.

### Build & run all five binaries

```bash
cargo build --bins
cargo run --bin 06_burn_linear_layer_configuration
cargo run --bin 07_burn_conv2d_layer
cargo run --bin 08_burn_maxpool2d_layer
cargo run --bin 09_burn_dropout_layer
cargo run --bin 10_burn_cross_entropy_loss
```

Each prints the verified shapes/counts/loss values described in that card. (Verified with
Rust 1.100.1 stable; every card's `main()` was run during authoring and its assertions
passed — param counts, conv output dims, dropout survival rates within ±2 % of `1−p`,
cross-entropy matching `−log(softmax)[correct]` to 4 decimals, gradient matching
`softmax − onehot` to 1e-3.)

### Run the actual Burn code

1. Edit `Cargo.toml`: uncomment the `burn = { ... }` dependency line.
2. In whichever card you want to run, change `#[cfg(any())]` on the relevant module to a
   real feature gate (e.g. `#[cfg(feature = "burn_wgpu")]`) or remove it entirely so the
   module compiles unconditionally.
3. Move that module's `fn main()` (or its body) to be the file's top-level `fn main()`.
4. `cargo run --release --bin <card-name> --features burn/wgpu`

## What each card teaches

- **Card 06 — Linear Layer Configuration:** `LinearConfig::new(d_in, d_out)`,
  `with_bias`, the `y = x·Wᵀ + b` shape contract, Kaiming-uniform init, and the
  `Config → init → forward` recipe pattern that every other layer follows. Includes a
  const-generic `TypedLinear` newtype exercise.
- **Card 07 — Conv2d Layer:** `Conv2dConfig::new([in, out], [kH, kW])`, stride/padding
  modes (`Same`/`Explicit`/`Valid`), the output-spatial-dim formula, 1×1 channel-mixing
  convs, and a stride-2 conv downsampler. Step 4 builds a pure-Rust `conv_out_shape`
  helper.
- **Card 08 — MaxPool2d Layer:** `MaxPool2dConfig::new([2,2]).init()` (no device needed!),
  the zero-parameter fact, per-channel operation, global max pooling, and the silent-
  data-loss warning when stride does not divide the input dim.
- **Card 09 — Dropout Layer:** `DropoutConfig::new(p)`, the `(x, &mut rng)` forward
  signature, train/eval mode propagation, inverted-dropout scaling (survivors × `1/(1−p)`),
  and a test harness proving eval mode is a bitwise identity.
- **Card 10 — Cross-Entropy Loss:** `CrossEntropyLossConfig::new()`, the logits-not-
  softmaxes contract, integer targets, `padding_idx` for NLP, the log-sum-exp numerical
  stability trick (logits=1000 stays finite), and the `softmax − onehot` gradient.

## Conventions used across all cards (consistent with batch 1)

- **Consistent naming:** `Mlp`, `ConvPoolBlock`, `B: Backend`, `device`, `logits`,
  `targets`, `x`, `y` — same identifiers in every card so cross-references read naturally.
- **No `foo`/`bar`:** every example uses a realistic domain (fraud detection, transformer
  attention projections, ResNet bottlenecks, language modeling, MNIST).
- **Predict-before-you-run:** each step ends with a question the reader should answer
  mentally before running the code.
- **Collapsible hints and solutions:** exercises use `<details><summary>` so the reader
  can attempt the problem before seeing the answer.
- **Verified arithmetic:** every printed number was computed by the standalone `main()`
  and cross-checked during authoring (param counts, output shapes, loss values,
  gradients).

## Relationship to batch 1

| Batch 1 (cards 01–05) | Batch 2 (cards 06–10) |
|---|---|
| Installation, workflow, training, custom loop, Module derive | The layer/loss primitives you compose inside Modules |
| "How do I use Burn?" | "What do I put inside my model?" |
| Start here if new to Burn | Start here if you know the workflow but need the layer zoo |

Batch 2's cards reference batch 1's cards in their "what to learn next" sections, and vice
versa — the two batches are designed to be read together.

## Requirements

- Rust 1.75 or newer (tested with 1.100.1 stable).
- For the actual Burn runs: a Vulkan-capable GPU with drivers for the `wgpu` cards
  (`libvulkan1`, `mesa-vulkan-drivers` on Linux), or just use the `ndarray` (CPU) feature.
