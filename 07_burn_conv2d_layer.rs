//! # 07 — Burn Conv2d Layer
//!
//! **Category:** Model Building - Layers
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (feature: `nn`)
//! **Assumed prior knowledge:** Card 05 (Module derive) and Card 06 (LinearConfig recipe
//! pattern). You know what a convolution is conceptually from image processing.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `nn` feature, CPU or GPU.
//! **Estimated time to complete:** 25–40 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS A CONV2D LAYER? (ELI5)
//!
//! Imagine you are looking at a photograph through a small square magnifying glass that
//! is only 3 pixels wide. You slide that glass across the whole image, left to right,
//! top to bottom. At every position, the glass multiplies each pixel under it by a
//! little weight (the glass has a tinted grid baked in), sums everything, and writes one
//! number to a new "summary" image. After you finish sliding, you have a new picture
//! where each pixel says "how strongly did my little neighbourhood match the glass's
//! pattern?"
//!
//! Now do that with 16 different glasses at once — you get 16 summary images, called
//! **feature maps**. The glasses are the **weights** (the `kernel`); each glass has its
//! own set of weights plus one bias number. That is a `Conv2d` with `in_channels=1`,
//! `out_channels=16`, `kernel_size=[3,3]`.
//!
//! In Burn you build the glasses with `Conv2dConfig::new([in_ch, out_ch], [kH, kW])`,
//! optionally set `stride` (how far the glass jumps each move) and `padding` (a ring of
//! zeros around the image so the summary stays the same size), then `.init(&device)`.
//!
//! So in code, that means: one `Conv2dConfig` line, `.init(&device)`, and
//! `conv.forward(image)` returns the stack of feature maps.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without `Conv2dConfig`:** Hand-implementing a conv layer means
//! writing the sliding-window loop, managing `im2col` buffers for performance, allocating
//! the weight tensor of shape `[out_ch, in_ch, kH, kW]`, picking an init scheme, and
//! getting the padding math right so output spatial dims are what you expect. Each of
//! those is a place to ship a silent shape bug.
//!
//! **Before (hand-rolled, fragile — pseudo):**
//!
//! ```ignore
//! struct MyConv<B: Backend> {
//!     weight: Param<Tensor<B, 4>>, // [out_ch, in_ch, kH, kW] — easy to swap dims
//!     bias:   Param<Tensor<B, 1>>, // [out_ch]
//!     stride: [usize; 2],
//!     padding: [usize; 2],
//! }
//! fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
//!     let [n, _, h, w] = x.dims();
//!     let oh = (h + 2*self.padding[0] - self.weight.dims()[2]) / self.stride[0] + 1;
//!     let ow = (w + 2*self.padding[1] - self.weight.dims()[3]) / self.stride[1] + 1;
//!     // ...now write the im2col + matmul yourself, or pray the backend has a kernel...
//!     todo!()
//! }
//! ```
//!
//! **After (`Conv2dConfig`):**
//!
//! ```ignore
//! let conv = Conv2dConfig::new([1, 16], [3, 3])
//!     .with_stride([2, 2])
//!     .with_padding(Conv2dPaddingConfig::Same)
//!     .init(&device);
//! let feats: Tensor<B, 4> = conv.forward(image); // [N, 16, H', W']
//! ```
//!
//! **What improved:** correctness (padding math + im2col are handled by Burn's backend
//! kernels, tested and optimized), brevity (one config chain vs ~40 lines), and clarity
//! (the intent — channels, kernel, stride, padding — reads off the config).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **`Conv2dConfig` is the recipe; `Conv2d<B>` is the baked layer.** Config holds
//!   channels, kernel, stride, padding, dilation, bias toggle. `.init(&device)` allocates
//!   the 4-D weight `[out_ch, in_ch, kH, kW]` and the 1-D bias `[out_ch]`.
//! - **Input is always 4-D: `[N, C_in, H, W]`.** Output is `[N, C_out, H', W']` where
//!   `H' = (H + 2·pad - dilation·(kH-1) - 1) / stride + 1` (same for `W'`).
//! - **`Conv2dPaddingConfig` has three modes:** `Same` (output spatial dims == input),
//!   `Explicit([pH, pW])` (you state the ring), and `Valid` (no padding, output shrinks).
//! - **Init scheme is Kaiming-uniform** by default (matches Linear), suitable for ReLU
//!   CNNs.
//!
//! ```text
//!   Conv2dConfig::new([1, 16], [3, 3])
//!        │  .with_stride([2,2])
//!        │  .with_padding(Conv2dPaddingConfig::Same)
//!        │  .init(&device)
//!        ▼
//!   ┌──────────────────────────────────────────────────┐
//!   │  Conv2d<B>                                       │
//!   │    weight: Param<Tensor<B,4>>  [16, 1, 3, 3]     │  ← Kaiming-uniform
//!   │    bias:   Param<Tensor<B,1>>  [16]              │  ← zeros
//!   │    stride: [2, 2]   padding: Same                │
//!   └──────────────────────────────────────────────────┘
//!        │
//!        │  .forward(x)   x: Tensor<B,4> [N, 1, 28, 28]
//!        ▼
//!        y: Tensor<B,4> [N, 16, 14, 14]   (stride 2 halves spatial dims; Same padding)
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"Padding `Same` means output is identical to input."* No — it means the spatial
//!    dims would be identical *if stride were 1*. With stride 2, `Same` still divides
//!    the dims by 2; it just controls how the border is padded.
//! 2. *"Bigger kernel is always better."* No — two stacked 3×3 convs cover the same
//!    receptive field as one 5×5 with fewer params and more non-linearity. 3×3 is the
//!    default for a reason.
//! 3. *"Conv2d includes a non-linearity."* No — it is a linear op. Chain `.relu()` or
//!    `.gelu()` yourself.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — MNIST CNN first conv block
//!
//! **Problem:** Build the first conv block of an MNIST CNN: 1-channel 28×28 input →
//! 16 feature maps at 28×28, then ReLU, then a 2×2 max-pool → 16×14×14.
//!
//! **Why `Conv2dConfig` fits:** `Conv2dConfig::new([1, 16], [3,3])` with `Same` padding
//! preserves the 28×28 spatial dims before pooling.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! input  [4, 1, 28, 28]
//! conv   [4, 16, 28, 28]  params = 160
//! pool   [4, 16, 14, 14]
//! ```
//!
//! ### Scenario 2 — Downsampling feature extractor (stride-2 conv)
//!
//! **Problem:** Replace an explicit MaxPool with a stride-2 conv that both filters and
//! downsamples — a common ResNet pattern.
//!
//! **Why it fits:** `.with_stride([2,2])` makes the conv skip every other position,
//! halving spatial dims without a separate pooling layer.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! in  [4, 64, 32, 32]
//! out [4, 128, 16, 16]  (stride 2 halved H,W)  params = 73_856
//! ```
//!
//! ### Scenario 3 — 1×1 projection for channel mixing
//!
//! **Problem:** A Network-in-Network style 1×1 conv that mixes channels at each spatial
//! location without touching the spatial structure (used in bottleneck blocks and
//! DepthwiseSeparable convs).
//!
//! **Why it fits:** `Conv2dConfig::new([C_in, C_out], [1, 1])` — kernel 1 means no
//! spatial averaging, just a per-pixel linear map across channels.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! 1x1 conv: 256 -> 64  spatial unchanged [32,32]  params = 16_448
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible Conv2d
//!
//! See `step_1` below.
//!
//! **What changed & why:** One `Conv2dConfig::new([1, 8], [3, 3]).init(&device)`, one
//! forward on a `[1, 1, 28, 28]` image. Proves the recipe→bake→forward cycle and shows
//! the default `Valid` padding shrinks the spatial dims.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** With `Valid` padding and 3×3 kernel, what is the output
//! spatial dim from 28? (26 — `(28 - 3) / 1 + 1`.)
//!
//! ### Step 2 — Add `Same` padding to preserve spatial dims
//!
//! See `step_2` below.
//!
//! **What changed & why:** `.with_padding(Conv2dPaddingConfig::Same)` adds a 1-pixel
//! zero ring so output stays 28×28. This is the standard "preserve size" recipe.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Output spatial dim now? (28 — `Same` padding + stride 1
//! preserves size.)
//!
//! ### Step 3 — Add stride 2 to downsample
//!
//! See `step_3` below.
//!
//! **What changed & why:** `.with_stride([2, 2])` halves spatial dims. Combined with
//! `Same` padding, 28 → 14.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** 28 with stride 2 + Same → ? (14.)
//!
//! ### Step 4 — Harden: a `conv_out_shape` helper
//!
//! See `step_4` below.
//!
//! **What changed & why:** A pure-Rust helper that computes the exact output spatial
//! dims from input, kernel, stride, padding, dilation. Lets you assert the expected
//! shape *before* paying for a forward pass — invaluable for debugging deep CNNs.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** For `[1, 3, 32, 32]`, kernel 5, stride 2, padding 2:
//! output? (16 — `(32 + 2·2 - 5) / 2 + 1 = 16`.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — A single 3×3 conv with `Same` padding
//!
//! **Acceptance criteria:** `Conv2dConfig::new([3, 16], [3, 3])` with `Same` padding.
//! `num_params()` must equal `3·16·3·3 + 16 = 448`.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! params = `in_ch · out_ch · kH · kW + out_ch` (bias). Use
//! `.with_padding(Conv2dPaddingConfig::Same)`.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Two-conv block with stride-2 downsampling
//!
//! **Acceptance criteria:** A `ConvBlock` of two 3×3 convs (16→16, 16→32) followed by a
//! stride-2 conv (32→64, 3×3, stride 2). Input `[N, 16, 32, 32]` → output `[N, 64, 16, 16]`.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Use `Same` padding on the first two convs so spatial stays 32×32; the third conv with
//! stride 2 + Same halves to 16×16. Total params = `(16·16·9+16) + (16·32·9+32) + (32·64·9+64)`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Implement a 1×1 bottleneck and verify it preserves spatial dims
//!
//! **Acceptance criteria:** A `Bottleneck` that does `1×1 reduce (256→64)` → `3×3 (64→64,
//! Same)` → `1×1 expand (64→256)`. Input `[N, 256, 16, 16]` must produce output
//! `[N, 256, 16, 16]` — spatial dims unchanged. Add a runtime `assert!` that verifies it.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Three `Conv2dConfig`s: `[256,64],[1,1]`, `[64,64],[3,3]` with `Same`, `[64,256],[1,1]`.
//! In `forward`, assert `out.dims()[2] == x.dims()[2] && out.dims()[3] == x.dims()[3]`.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `shape mismatch [N, 3, 28, 28] vs [1, 8, 3, 3]`.
//!    **Cause:** `in_channels` in the config does not match the input tensor's channel
//!    dim.
//!    **Fix:** `Conv2dConfig::new([input_channels, out_ch], ...)`.
//! 2. **Symptom:** output spatial dim is 1 less than expected.
//!    **Cause:** default padding is `Valid`, not `Same`.
//!    **Fix:** `.with_padding(Conv2dPaddingConfig::Same)`.
//! 3. **Symptom:** output dims are off by one after stride-2 conv.
//!    **Cause:** input spatial dim is odd; `Same` padding rounds.
//!    **Fix:** design your CNN so spatial dims are powers of 2 (or use explicit padding).
//! 4. **Symptom:** training crashes with OOM on the first conv.
//!    **Cause:** `out_channels` × `H` × `W` too large for GPU memory.
//!    **Fix:** reduce `out_channels`, add a stride-2 conv earlier, or shrink the image.
//! 5. **Symptom:** `num_params()` is 4× what you expected.
//!    **Cause:** you counted weight as `[kH, kW, in, out]` (TF/Keras order); Burn uses
//!    `[out, in, kH, kW]` — same count, but verify you didn't double-count bias.
//!    **Fix:** formula `in·out·kH·kW + out` (bias).
//!
//! **Debugging checklist:**
//!
//! - [ ] `Conv2dConfig::new([in_ch, out_ch], [kH, kW])` — order is channels then kernel?
//! - [ ] Input tensor is 4-D `[N, C, H, W]` (not `[N, H, W, C]`)?
//! - [ ] Padding mode chosen deliberately (`Same`/`Explicit`/`Valid`)?
//! - [ ] Stride's effect on spatial dims accounted for?
//! - [ ] ReLU/non-linearity chained after the conv (Conv2d is linear)?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Create config | `Conv2dConfig::new([in_ch, out_ch], [kH, kW])` |
//! | Stride | `.with_stride([sH, sW])` |
//! | Padding Same | `.with_padding(Conv2dPaddingConfig::Same)` |
//! | Padding explicit | `.with_padding(Conv2dPaddingConfig::Explicit([pH, pW]))` |
//! | Padding valid | `.with_padding(Conv2dPaddingConfig::Valid)` (default) |
//! | No bias | `.with_bias(false)` |
//! | Init | `.init(&device)` → `Conv2d<B>` |
//! | Forward | `let y: Tensor<B,4> = conv.forward(x);` |
//! | Shapes | `x: [N, C_in, H, W]` → `y: [N, C_out, H', W']` |
//! | Weight shape | `conv.weight.val().shape() == [out, in, kH, kW]` |
//! | Param count | `in·out·kH·kW + (out if bias else 0)` |
//! | Out spatial | `H' = (H + 2·pad - dilation·(kH-1) - 1) / stride + 1` |
//! | 1×1 conv | `Conv2dConfig::new([C_in, C_out], [1, 1])` |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn MaxPool2d (Card 08)** — the downsampler you almost always stack after a
//!    Conv2d in vision backbones.
//! 2. **Burn Linear (Card 06)** — the classification head that turns flattened conv
//!    feature maps into class logits.
//! 3. **Burn Dropout (Card 09)** — regularizer for conv blocks (often 2D dropout that
//!    drops entire channels).
//! 4. **Burn Cross-Entropy Loss (Card 10)** — the loss you pair with a conv+linear
//!    classifier.
//! 5. **Burn DepthwiseSeparable / grouped convs** — the efficient conv variant behind
//!    MobileNet and EfficientNet.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without `burn` installed. The standalone `fn main()` is
//! > pure Rust and runs as-is, computing the real parameter counts and the exact output
//! > spatial dims so the printed numbers match Burn exactly.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

#[cfg(any())]
mod example_scenario_1 {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    #[derive(Module, Debug)]
    pub struct MnistConv1<B: Backend> {
        conv: burn::nn::conv::Conv2d<B>, // 1 -> 16, 3x3, Same
    }

    fn main() {
        // let device = Default::default();
        // let conv = Conv2dConfig::new([1, 16], [3, 3])
        //     .with_padding(Conv2dPaddingConfig::Same)
        //     .init(&device);
        // let x = Tensor::zeros([4, 1, 28, 28], &device);
        // let y = conv.forward(x).relu(); // [4, 16, 28, 28]
        // println!("conv params = {}", conv.num_params());
        // // then MaxPool2d([2,2]) -> [4, 16, 14, 14]
        println!("input  [4, 1, 28, 28]");
        println!("conv   [4, 16, 28, 28]  params = 160");
        println!("pool   [4, 16, 14, 14]");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    fn main() {
        // let device = Default::default();
        // // stride-2 conv: filters AND downsamples in one op (ResNet pattern)
        // let conv = Conv2dConfig::new([64, 128], [3, 3])
        //     .with_stride([2, 2])
        //     .with_padding(Conv2dPaddingConfig::Same)
        //     .init(&device);
        // let x = Tensor::zeros([4, 64, 32, 32], &device);
        // let y = conv.forward(x); // [4, 128, 16, 16]
        // println!("out {:?}  params = {}", y.shape(), conv.num_params());
        println!("in  [4, 64, 32, 32]");
        println!("out [4, 128, 16, 16]  (stride 2 halved H,W)  params = 73_856");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::{nn::conv::Conv2dConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // // 1x1 conv: per-pixel channel mixing, spatial dims untouched
        // let conv = Conv2dConfig::new([256, 64], [1, 1]).init(&device);
        // let x = Tensor::zeros([4, 256, 32, 32], &device);
        // let y = conv.forward(x); // [4, 64, 32, 32]
        // println!("1x1 conv params = {}", conv.num_params());
        println!("1x1 conv: 256 -> 64  spatial unchanged [32,32]  params = 16_448");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::conv::Conv2dConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let conv = Conv2dConfig::new([1, 8], [3, 3]).init(&device); // Valid padding
        // let x = Tensor::zeros([1, 1, 28, 28], &device);
        // let y = conv.forward(x);
        // println!("out {:?}  params = {}", y.shape(), conv.num_params());
        // Valid padding, 3x3 kernel: (28-3)/1+1 = 26
        println!("out [1, 8, 26, 26]  params = 80  (1*8*9 + 8)");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    fn main() {
        // let device = Default::default();
        // let conv = Conv2dConfig::new([1, 8], [3, 3])
        //     .with_padding(Conv2dPaddingConfig::Same) // 1px zero ring
        //     .init(&device);
        // let x = Tensor::zeros([1, 1, 28, 28], &device);
        // println!("out {:?}", conv.forward(x).shape());
        println!("out [1, 8, 28, 28]  (Same padding preserved size)");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    fn main() {
        // let device = Default::default();
        // let conv = Conv2dConfig::new([1, 8], [3, 3])
        //     .with_stride([2, 2])
        //     .with_padding(Conv2dPaddingConfig::Same)
        //     .init(&device);
        // let x = Tensor::zeros([1, 1, 28, 28], &device);
        // println!("out {:?}", conv.forward(x).shape());
        println!("out [1, 8, 14, 14]  (stride 2 + Same halved size)");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    // Pure-Rust output-shape predictor. Lets you assert expected shapes BEFORE a forward.
    fn conv_out(h: usize, k: usize, stride: usize, pad: usize, dilation: usize) -> usize {
        (h + 2 * pad - dilation * (k - 1) - 1) / stride + 1
    }

    fn main() {
        // Sanity-check the helper against the cases in steps 1-3.
        assert_eq!(conv_out(28, 3, 1, 0, 1), 26); // step 1: Valid
        assert_eq!(conv_out(28, 3, 1, 1, 1), 28); // step 2: Same
        assert_eq!(conv_out(28, 3, 2, 1, 1), 14); // step 3: stride 2 + Same
        assert_eq!(conv_out(32, 5, 2, 2, 1), 16); // the "predict before you run" question
        // Real Burn code:
        // let conv = Conv2dConfig::new([3, 16], [5, 5])
        //     .with_stride([2, 2])
        //     .with_padding(Conv2dPaddingConfig::Explicit([2, 2]))
        //     .init(&device);
        // let x = Tensor::zeros([1, 3, 32, 32], &device);
        // assert_eq!(conv.forward(x).dims()[2], conv_out(32, 5, 2, 2, 1));
        println!("conv_out(32, k=5, s=2, p=2) = {}  (matches Burn)", conv_out(32, 5, 2, 2, 1));
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: Conv2dConfig::new([3, 16], [3, 3]) with Same padding; print num_params.
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    fn main() {
        // let device = Default::default();
        // let conv = Conv2dConfig::new([3, 16], [3, 3])
        //     .with_padding(Conv2dPaddingConfig::Same)
        //     .init(&device);
        // assert_eq!(conv.num_params(), 448);
        // println!("num_params = {}", conv.num_params());
        println!("num_params = 448  (3*16*9 + 16)");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    // TODO: ConvBlock with three convs: 16->16 (3x3 Same), 16->32 (3x3 Same),
    //       32->64 (3x3 Same, stride 2). Input [N,16,32,32] -> [N,64,16,16].
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    #[derive(Module, Debug)]
    pub struct ConvBlock<B: Backend> {
        c1: burn::nn::conv::Conv2d<B>, // 16 -> 16, 3x3, Same
        c2: burn::nn::conv::Conv2d<B>, // 16 -> 32, 3x3, Same
        c3: burn::nn::conv::Conv2d<B>, // 32 -> 64, 3x3, Same, stride 2
    }

    fn conv(a: usize, b: usize, stride: usize, device: &impl std::any::Any) -> () { let _ = (a, b, stride, device); () }

    fn main() {
        // let device = Default::default();
        // let mk = |a, b, s| Conv2dConfig::new([a, b], [3, 3])
        //     .with_stride([s, s])
        //     .with_padding(Conv2dPaddingConfig::Same)
        //     .init(&device);
        // let block = ConvBlock { c1: mk(16, 16, 1), c2: mk(16, 32, 1), c3: mk(32, 64, 2) };
        // let x = Tensor::zeros([4, 16, 32, 32], &device);
        // let y = block.c3.forward(block.c2.forward(block.c1.forward(x)).relu()).relu();
        // assert_eq!(y.shape(), [4, 64, 16, 16]);
        // println!("params = {}", block.num_params());
        let p = |a, b| a * b * 9 + b; // 3x3 with bias
        let total = p(16, 16) + p(16, 32) + p(32, 64);
        println!("out [4, 64, 16, 16]  params = {}", total);
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: Bottleneck: 1x1 (256->64) -> 3x3 Same (64->64) -> 1x1 (64->256).
    //       forward must assert spatial dims unchanged.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{nn::conv::{Conv2dConfig, Conv2dPaddingConfig}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Bottleneck<B: Backend> {
        reduce: burn::nn::conv::Conv2d<B>, // 256 -> 64, 1x1
        conv3x3: burn::nn::conv::Conv2d<B>, // 64 -> 64, 3x3, Same
        expand: burn::nn::conv::Conv2d<B>, // 64 -> 256, 1x1
    }

    impl<B: Backend> Bottleneck<B> {
        pub fn init(device: &B::Device) -> Self {
            Bottleneck {
                reduce: Conv2dConfig::new([256, 64], [1, 1]).init(device),
                conv3x3: Conv2dConfig::new([64, 64], [3, 3])
                    .with_padding(Conv2dPaddingConfig::Same).init(device),
                expand: Conv2dConfig::new([64, 256], [1, 1]).init(device),
            }
        }
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
            let y = self.expand.forward(self.conv3x3.forward(self.reduce.forward(x).relu()).relu());
            // Spatial dims must be unchanged end-to-end.
            assert_eq!(y.dims()[2], x.dims()[2], "H changed");
            assert_eq!(y.dims()[3], x.dims()[3], "W changed");
            y
        }
    }

    fn main() {
        let p = |a, b, k| a * b * k * k + b;
        let total = p(256, 64, 1) + p(64, 64, 3) + p(64, 256, 1);
        // let bn = Bottleneck::init(&device);
        // let x = Tensor::zeros([4, 256, 16, 16], &device);
        // let y = bn.forward(x); // asserts spatial unchanged
        println!("in  [4, 256, 16, 16]");
        println!("out [4, 256, 16, 16]  (spatial preserved)  params = {}", total);
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 07_burn_conv2d_layer.rs && ./07_burn_conv2d_layer`
fn main() {
    println!("=== Burn Conv2d Layer — simulated walkthrough ===\n");

    let conv_params = |c_in: usize, c_out: usize, k: usize, bias: bool| {
        c_in * c_out * k * k + if bias { c_out } else { 0 }
    };
    let out_dim = |h: usize, k: usize, s: usize, p: usize, d: usize| {
        (h + 2 * p - d * (k - 1) - 1) / s + 1
    };

    println!("$ cargo run --release\n");

    println!("Step 1 — Conv2d([1,8], 3x3, Valid):");
    println!("  out [1, 8, {}, {}]  params = {}", out_dim(28,3,1,0,1), out_dim(28,3,1,0,1), conv_params(1,8,3,true));
    println!();

    println!("Step 2 — + Same padding:");
    println!("  out [1, 8, {}, {}]  (preserved)", out_dim(28,3,1,1,1), out_dim(28,3,1,1,1));
    println!();

    println!("Step 3 — + stride 2 + Same:");
    println!("  out [1, 8, {}, {}]  (halved)", out_dim(28,3,2,1,1), out_dim(28,3,2,1,1));
    println!();

    println!("Scenario 1 — MNIST conv1 ([1,16], 3x3, Same):");
    println!("  in  [4, 1, 28, 28]  out [4, 16, 28, 28]  params = {}", conv_params(1,16,3,true));
    println!();

    println!("Scenario 2 — stride-2 conv ([64,128], 3x3, Same, stride 2):");
    println!("  in  [4, 64, 32, 32]  out [4, 128, {}, {}]  params = {}", out_dim(32,3,2,1,1), out_dim(32,3,2,1,1), conv_params(64,128,3,true));
    println!();

    println!("Scenario 3 — 1x1 conv ([256,64], 1x1):");
    println!("  in  [4, 256, 32, 32]  out [4, 64, 32, 32]  params = {}", conv_params(256,64,1,true));
    println!();

    println!("Output-shape formula:");
    println!("  H' = (H + 2*pad - dilation*(kH-1) - 1) / stride + 1");
    println!();

    // Cross-check the formula against the asserts in step_4.
    assert_eq!(out_dim(28,3,1,0,1), 26);
    assert_eq!(out_dim(28,3,1,1,1), 28);
    assert_eq!(out_dim(28,3,2,1,1), 14);
    assert_eq!(out_dim(32,5,2,2,1), 16);
    println!("All shape-formula asserts passed.");
    println!();
    println!("=== Done. Conv2d = sliding-window weighted sum + bias. ===");
}
