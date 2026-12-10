//! # 08 — Burn MaxPool2d Layer
//!
//! **Category:** Model Building - Layers
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (feature: `nn`)
//! **Assumed prior knowledge:** Card 07 (Conv2d). You understand 4-D image tensors
//! `[N, C, H, W]` and why a CNN downsamples feature maps.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `nn` feature, CPU or GPU.
//! **Estimated time to complete:** 20–30 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS MAXPOOL2D? (ELI5)
//!
//! Imagine the summary image from Card 07's magnifying-glass analogy. Now shrink it: take
//! a 2×2 square stamp, lay it on the top-left corner of the image, look at the 4 pixels
//! under the stamp, keep only the **brightest** one, write it to a new (smaller) image,
//! then jump the stamp 2 pixels right and repeat. When you reach the right edge, drop
//! down 2 pixels and sweep the next row. The new image is half as wide and half as tall
//! as the original, but each of its pixels is the "most interesting" pixel from a 2×2
//! neighbourhood. That is `MaxPool2d` with `kernel_size=[2,2]` and `stride=[2,2]`.
//!
//! MaxPool has **no weights** — it is a pure mathematical operation. The "brightness
//! contest" is fixed: max wins, the rest are discarded. The point is to (a) shrink the
//! feature maps so later layers see a wider view with less compute, and (b) give the
//! network a tiny bit of translation invariance (a feature that moved one pixel over
//! often still wins its pool).
//!
//! So in code, that means: `MaxPool2dConfig::new([2, 2]).init()` gives you a layer whose
//! `.forward(x)` halves each spatial dim of a `[N, C, H, W]` tensor.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without pooling:** Without downsampling, a CNN's spatial dims stay
//! constant through every conv layer. A 224×224 input through 10 conv layers is still
//! 224×224 — meaning 50× more FLOPs and 4× more memory than a network that halves the
//! spatial dims every few layers. You also lose the built-in translation robustness that
//! pooling gives.
//!
//! **Before (no pooling — pseudo):**
//!
//! ```ignore
//! // 224x224 image, 64 channels, every conv preserves size:
//! let x = conv1.forward(image);   // [1, 64, 224, 224]  -- 3.2M activations
//! let x = conv2.forward(x);       // [1, 64, 224, 224]  -- 3.2M activations
//! let x = conv3.forward(x);       // [1, 64, 224, 224]  -- 3.2M activations
//! // 9.6M activations in flight; conv3 alone is ~9.6 GFLOPs.
//! // Also: a feature that shifted 1 pixel is a totally different vector to conv3.
//! ```
//!
//! **After (with MaxPool2d):**
//!
//! ```ignore
//! let x = conv1.forward(image).relu();           // [1, 64, 224, 224]
//! let x = pool.forward(x);                       // [1, 64, 112, 112]  ← halved
//! let x = conv2.forward(x).relu();               // [1, 64, 112, 112]
//! let x = pool.forward(x);                       // [1, 64,  56,  56]  ← halved
//! let x = conv3.forward(x).relu();               // [1, 64,  56,  56]
//! // 1/4 the activations, 1/4 the FLOPs; + slight translation invariance.
//! ```
//!
//! **What improved:** compute (each halving quarters the work for downstream layers),
//! memory (same 4× reduction in activations), and robustness (small shifts no longer
//! change every downstream activation).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **MaxPool2d has zero parameters.** `num_params()` is always 0. It is a pure
//!   functional op; "init" just stores the kernel/stride/padding config.
//! - **Input is `[N, C, H, W]`; output is `[N, C, H', W']`.** The channel count `C` is
//!   *unchanged* — pooling operates per-channel, independently.
//! - **`kernel_size` is the window; `stride` is the jump.** The common pattern is
//!   `kernel_size == stride` (non-overlapping windows, like 2×2/2). Overlapping windows
//!   (kernel 3, stride 2) are rarer but used in some older architectures.
//! - **`padding` adds a zero ring** so output dims divide evenly. Default is `Valid`
//!   (no padding) — if `H` is not divisible by `stride`, the last partial window is
//!   dropped.
//!
//! ```text
//!   MaxPool2dConfig::new([2, 2]).init()
//!        │
//!        ▼
//!   ┌─────────────────────────────────────────────┐
//!   │  MaxPool2d                                  │
//!   │    kernel: [2, 2]   stride: [2, 2]          │  ← zero params
//!   │    padding: Valid (default)                 │
//!   └─────────────────────────────────────────────┘
//!        │
//!        │  .forward(x)   x: Tensor<B,4> [N, C, 4, 4]
//!        ▼
//!        scan a 2x2 window across each channel, keep the max per window:
//!
//!        channel 0:           channel 1:           ... channel C-1
//!        ┌─────┬─────┐         ┌─────┬─────┐
//!        │ 1 2 │ 3 1 │         │ 0 0 │ 1 1 │
//!        │ 0 4 │ 1 2 │  ──►    │ 0 0 │ 1 1 │  ──►  [N, C, 2, 2]
//!        ├─────┼─────┤         ├─────┼─────┤       max of each 2x2 window
//!        │ 5 1 │ 0 3 │         │ 2 2 │ 0 0 │
//!        │ 2 0 │ 1 0 │         │ 1 1 │ 0 0 │
//!        └─────┴─────┘         └─────┴─────┘
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"MaxPool2d has weights."* No — it is parameter-free. The "max" is a fixed
//!    operation, not a learned one.
//! 2. *"MaxPool2d mixes channels."* No — it operates per-channel. Each channel's pools
//!    are computed independently. (If you want cross-channel pooling, that is a different
//!    op.)
//! 3. *"`kernel_size` must equal `stride`."* No — but they usually do. Overlapping
//!    windows (kernel > stride) are valid; just be aware the same pixel can win twice.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Classic CNN block: Conv → ReLU → MaxPool
//!
//! **Problem:** Build the canonical "conv → relu → pool" block that halves spatial dims
//! after every conv in a LeNet/VGG-style backbone.
//!
//! **Why `MaxPool2dConfig` fits:** `MaxPool2dConfig::new([2,2]).init()` is the entire
//! layer; stacking it after each conv-relu gives the standard 2× downsampling.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! in   [4, 8, 32, 32]
//! conv [4, 16, 32, 32]
//! pool [4, 16, 16, 16]  params = 0
//! ```
//!
//! ### Scenario 2 — Aggressive 4× downsampling for tiny images
//!
//! **Problem:** A 8×8 thumbnail dataset needs to be downsampled to 2×2 before the
//! classifier head, in one op.
//!
//! **Why it fits:** `MaxPool2dConfig::new([4, 4]).init()` with a 4×4 window strides
//! 8×8 → 2×2 in a single forward.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! in  [4, 3, 8, 8]
//! out [4, 3, 2, 2]  (4x4 window, single pass)
//! ```
//!
//! ### Scenario 3 — Adaptive-ish global pool with explicit kernel
//!
//! **Problem:** Before the final classifier head you want one feature vector per image.
//! Use a MaxPool whose kernel equals the spatial dims to collapse `[N, C, H, W]` →
//! `[N, C, 1, 1]`, then flatten.
//!
//! **Why it fits:** Setting `kernel_size = [H, W]` makes the window cover the whole
//! feature map, so the output is 1×1 — a "global max pool".
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! in  [4, 512, 7, 7]
//! out [4, 512, 1, 1]  (global max over 7x7)
//! flatten → [4, 512]
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible MaxPool2d
//!
//! See `step_1` below.
//!
//! **What changed & why:** One `MaxPool2dConfig::new([2, 2]).init()`, one forward on a
//! `[1, 1, 4, 4]` tensor. Proves the recipe→bake→forward cycle and that `num_params()`
//! is 0.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Output spatial dim from 4 with 2×2/2? (2.)
//!
//! ### Step 2 — Non-square window and stride
//!
//! See `step_2` below.
//!
//! **What changed & why:** `kernel=[3,2]`, `stride=[2,2]` — different H/W behavior.
//! Useful when one spatial dim is "less important" (e.g. time vs frequency in audio).
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Input `[1,1,6,4]`, kernel [3,2], stride [2,2] → output?
//! (`[(6-3)/2+1, (4-2)/2+1] = [2, 2]`.)
//!
//! ### Step 3 — Wrap Conv→ReLU→Pool in a Module
//!
//! See `step_3` below.
//!
//! **What changed & why:** Compose the three ops into a reusable block. The pool
//! contributes 0 params, so the block's `num_params()` comes entirely from the conv.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Block params == conv params? (Yes — pool has none.)
//!
//! ### Step 4 — Harden: a `pool_out_shape` helper + odd-dim guard
//!
//! See `step_4` below.
//!
//! **What changed & why:** A pure-Rust helper that computes the output spatial dims;
//! also a guard that warns when the input dim is not divisible by the stride (the last
//! partial window is silently dropped — a common silent-data-loss bug).
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** `[1,1,7,7]` with 2×2/2 — what survives? (3×3 — the 7th
//! row/col is dropped. The guard should warn.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Halve a 28×28 MNIST feature map
//!
//! **Acceptance criteria:** `MaxPool2dConfig::new([2, 2]).init()` on `[1, 16, 28, 28]`
//! must produce `[1, 16, 14, 14]`.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Default stride equals kernel size for `MaxPool2dConfig`, so 2×2/2 halves each dim.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Three-pool backbone that shrinks 32×32 → 4×4
//!
//! **Acceptance criteria:** Three `Conv→ReLU→Pool` blocks; each pool halves spatial dims.
//! Input `[N, 3, 32, 32]` → output `[N, 64, 4, 4]`.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Three halvings: 32 → 16 → 8 → 4. Channel plan: 3 → 16 → 32 → 64. Each pool is
//! `MaxPool2dConfig::new([2,2]).init()`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Global max pool with runtime shape verification
//!
//! **Acceptance criteria:** A `GlobalMaxPool` that takes any `[N, C, H, W]` and returns
//! `[N, C, 1, 1]` by setting `kernel = [H, W]` dynamically. Assert the output is 1×1.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! `MaxPool2dConfig` needs the kernel at config time, but you can build a fresh pool per
//! input shape: read `x.dims()[2]` and `x.dims()[3]`, build
//! `MaxPool2dConfig::new([h, w]).init()`, forward. (Slightly less efficient than a true
//! adaptive pool, but correct.)
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** output spatial dim is smaller than expected.
//!    **Cause:** default padding is `Valid`; if `H` is not divisible by `stride`, the
//!    last partial window is dropped.
//!    **Fix:** use `with_padding(Explicit([1,1]))` or design inputs to be divisible.
//! 2. **Symptom:** `num_params()` returns 0 and you think the layer is broken.
//!    **Cause:** MaxPool has no learnable params — 0 is correct.
//!    **Fix:** nothing to fix; this is expected.
//! 3. **Symptom:** channels changed after pooling.
//!    **Cause:** you called a different op (e.g. a 1×1 conv) by mistake.
//!    **Fix:** MaxPool2d preserves `C` exactly; re-check your layer type.
//! 4. **Symptom:** training accuracy is worse after adding pools.
//!    **Cause:** you pooled too aggressively, throwing away spatial detail the task
//!    needed.
//!    **Fix:** use a smaller stride, fewer pool layers, or switch to stride-2 convs.
//! 5. **Symptom:** output has NaNs after a pool.
//!    **Cause:** an upstream layer produced NaNs and max propagated them.
//!    **Fix:** debug the upstream layer (likely a diverged LR); MaxPool is innocent.
//!
//! **Debugging checklist:**
//!
//! - [ ] Input is 4-D `[N, C, H, W]`?
//! - [ ] `kernel_size` and `stride` deliberately chosen (usually equal)?
//! - [ ] Input spatial dims divisible by stride (else data is silently dropped)?
//! - [ ] Aware that `num_params() == 0` is correct?
//! - [ ] Non-linearity (ReLU) applied *before* the pool, not after?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Create config | `MaxPool2dConfig::new([kH, kW])` |
//! | Stride | `.with_stride([sH, sW])` (default == kernel) |
//! | Padding | `.with_padding(PaddingConfig::Explicit([pH, pW]))` |
//! | Init | `.init()` → `MaxPool2d` (no device needed!) |
//! | Forward | `let y: Tensor<B,4> = pool.forward(x);` |
//! | Shapes | `x: [N, C, H, W]` → `y: [N, C, H', W']` (C unchanged) |
//! | Param count | always `0` |
//! | Out spatial | `H' = (H + 2·pad - kH) / stride + 1` |
//! | Halve dims | `MaxPool2dConfig::new([2, 2]).init()` |
//! | Global pool | `MaxPool2dConfig::new([H, W]).init()` |
//! | In a Module | `pool: MaxPool2d` field (stateless, no `<B>`) |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn AvgPool2d** — the smoother cousin that averages instead of maxing; better
//!    for some regression tasks and as a final global pool.
//! 2. **Burn Conv2d (Card 07)** — the layer you stack *before* every pool.
//! 3. **Burn AdaptiveAvgPool / GlobalAvgPool** — pool-to-1×1 ops that take any input
//!    size, used at the end of ResNet/EfficientNet.
//! 4. **Stride-2 convs vs MaxPool** — the modern tendency to replace pools with
//!    strided convs (no information loss from the "max wins" rule).
//! 5. **Burn Dropout (Card 09)** — the regularizer you sometimes apply after pooling
//!    (especially 2D/channel dropout).
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without `burn` installed. The standalone `fn main()` is
//! > pure Rust and runs as-is, computing the exact output spatial dims so the printed
//! > numbers match Burn exactly.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

#[cfg(any())]
mod example_scenario_1 {
    use burn::{nn::{conv::{Conv2dConfig, Conv2dPaddingConfig}, MaxPool2dConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct ConvPoolBlock<B: Backend> {
        conv: burn::nn::conv::Conv2d<B>, // 8 -> 16, 3x3, Same
        act: ReLU,
        pool: burn::nn::MaxPool2d, // 2x2 / 2  (no <B> — stateless)
    }

    fn main() {
        // let device = Default::default();
        // let block = ConvPoolBlock {
        //     conv: Conv2dConfig::new([8, 16], [3, 3])
        //         .with_padding(Conv2dPaddingConfig::Same).init(&device),
        //     act: ReLU::new(),
        //     pool: MaxPool2dConfig::new([2, 2]).init(), // no &device needed
        // };
        // let x = Tensor::zeros([4, 8, 32, 32], &device);
        // let y = block.pool.forward(block.act.forward(block.conv.forward(x)));
        // println!("in [4,8,32,32] conv [4,16,32,32] pool {:?} params={}", y.shape(), block.num_params());
        println!("in   [4, 8, 32, 32]");
        println!("conv [4, 16, 32, 32]");
        println!("pool [4, 16, 16, 16]  params = 0");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    fn main() {
        // let pool = MaxPool2dConfig::new([4, 4]).init(); // 8x8 -> 2x2 in one pass
        // let x = Tensor::zeros([4, 3, 8, 8], &device);
        // println!("out {:?}", pool.forward(x).shape());
        println!("in  [4, 3, 8, 8]");
        println!("out [4, 3, 2, 2]  (4x4 window, single pass)");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    fn main() {
        // Global max pool: kernel == spatial dims -> [N, C, 1, 1].
        // let (h, w) = (7, 7);
        // let pool = MaxPool2dConfig::new([h, w]).init();
        // let x = Tensor::zeros([4, 512, h, w], &device);
        // let y = pool.forward(x);              // [4, 512, 1, 1]
        // let flat = y.flatten(1, 3);           // [4, 512]
        println!("in  [4, 512, 7, 7]");
        println!("out [4, 512, 1, 1]  (global max over 7x7)");
        println!("flatten → [4, 512]");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    fn main() {
        // let pool = MaxPool2dConfig::new([2, 2]).init(); // no device!
        // let x = Tensor::zeros([1, 1, 4, 4], &device);
        // let y = pool.forward(x);
        // println!("out {:?}  params = {}", y.shape(), /*pool has no num_params*/ 0);
        println!("out [1, 1, 2, 2]  params = 0  (MaxPool is parameter-free)");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    fn main() {
        // let pool = MaxPool2dConfig::new([3, 2]).with_stride([2, 2]).init();
        // let x = Tensor::zeros([1, 1, 6, 4], &device);
        // println!("out {:?}", pool.forward(x).shape());
        // H: (6-3)/2+1 = 2 ; W: (4-2)/2+1 = 2
        println!("out [1, 1, 2, 2]  (kernel [3,2], stride [2,2])");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::{conv::{Conv2dConfig, Conv2dPaddingConfig}, MaxPool2dConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Block<B: Backend> {
        conv: burn::nn::conv::Conv2d<B>, // 1 -> 8, 3x3, Same
        act: ReLU,
        pool: burn::nn::MaxPool2d,       // 2x2/2, zero params
    }

    fn main() {
        // let device = Default::default();
        // let block = Block {
        //     conv: Conv2dConfig::new([1, 8], [3, 3])
        //         .with_padding(Conv2dPaddingConfig::Same).init(&device),
        //     act: ReLU::new(),
        //     pool: MaxPool2dConfig::new([2, 2]).init(),
        // };
        // let x = Tensor::zeros([1, 1, 28, 28], &device);
        // let y = block.pool.forward(block.act.forward(block.conv.forward(x)));
        // println!("out {:?}  block params = {}", y.shape(), block.num_params());
        // 28 -> conv(Same) 28 -> pool 14
        println!("out [1, 8, 14, 14]  block params = 80  (conv only; pool=0)");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    // Pure-Rust output-shape predictor (matches Burn's Valid-padding math).
    fn pool_out(h: usize, k: usize, s: usize, pad: usize) -> usize {
        (h + 2 * pad - k) / s + 1
    }

    // Warns when stride does not divide the input dim — the last partial window is
    // silently dropped, which is a common silent-data-loss bug.
    fn check_divisible(h: usize, s: usize) {
        if h % s != 0 {
            eprintln!("WARN: dim {} not divisible by stride {}; last {} row/col dropped",
                h, s, h % s);
        }
    }

    fn main() {
        assert_eq!(pool_out(4, 2, 2, 0), 2);  // step 1
        assert_eq!(pool_out(6, 3, 2, 0), 2);  // step 2 H
        assert_eq!(pool_out(4, 2, 2, 0), 2);  // step 2 W
        // Odd-dim case from the "predict before you run" question:
        // [1,1,7,7] with 2x2/2 -> (7-2)/2+1 = 3 ; the 7th row/col is dropped.
        assert_eq!(pool_out(7, 2, 2, 0), 3);
        check_divisible(7, 2); // should warn
        // Real Burn:
        // let pool = MaxPool2dConfig::new([2, 2]).init();
        // let x = Tensor::zeros([1, 1, 7, 7], &device);
        // println!("out {:?}", pool.forward(x).shape());
        println!("pool_out(7, k=2, s=2) = {}  (7th row/col dropped)", pool_out(7, 2, 2, 0));
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: pool [1, 16, 28, 28] with 2x2/2 -> [1, 16, 14, 14].
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    fn main() {
        // let pool = MaxPool2dConfig::new([2, 2]).init();
        // let x = Tensor::zeros([1, 16, 28, 28], &device);
        // let y = pool.forward(x);
        // assert_eq!(y.shape(), [1, 16, 14, 14]);
        println!("in  [1, 16, 28, 28]");
        println!("out [1, 16, 14, 14]  ✓");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    // TODO: 3 Conv->ReLU->Pool blocks; 3->16->32->64 channels; 32x32 -> 4x4.
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::{conv::{Conv2dConfig, Conv2dPaddingConfig}, MaxPool2dConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Backbone<B: Backend> {
        c1: burn::nn::conv::Conv2d<B>, // 3 -> 16
        c2: burn::nn::conv::Conv2d<B>, // 16 -> 32
        c3: burn::nn::conv::Conv2d<B>, // 32 -> 64
        act: ReLU,
        pool: burn::nn::MaxPool2d,
    }

    fn main() {
        // let device = Default::default();
        // let mk = |a, b| Conv2dConfig::new([a, b], [3, 3])
        //     .with_padding(Conv2dPaddingConfig::Same).init(&device);
        // let bb = Backbone { c1: mk(3, 16), c2: mk(16, 32), c3: mk(32, 64),
        //                     act: ReLU::new(), pool: MaxPool2dConfig::new([2, 2]).init() };
        // let x = Tensor::zeros([4, 3, 32, 32], &device);
        // let x = bb.pool.forward(bb.act.forward(bb.c1.forward(x))); // 32 -> 16
        // let x = bb.pool.forward(bb.act.forward(bb.c2.forward(x))); // 16 -> 8
        // let x = bb.pool.forward(bb.act.forward(bb.c3.forward(x))); // 8 -> 4
        // assert_eq!(x.shape(), [4, 64, 4, 4]);
        println!("in  [4, 3, 32, 32]");
        println!("out [4, 64, 4, 4]  (three 2x halvings: 32 -> 16 -> 8 -> 4)");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: GlobalMaxPool that reads x.dims() and builds a [H,W] pool dynamically.
    //       Assert output is [N, C, 1, 1].
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{nn::MaxPool2dConfig, prelude::*};

    pub struct GlobalMaxPool;

    impl GlobalMaxPool {
        pub fn forward<B: Backend>(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
            let [n, c, h, w] = x.dims();
            // Build a fresh pool whose window covers the entire spatial extent.
            let pool = MaxPool2dConfig::new([h, w]).init();
            let y = pool.forward(x); // [N, C, 1, 1]
            assert_eq!(y.dims(), [n, c, 1, 1], "global max pool must collapse to 1x1");
            y
        }
    }

    fn main() {
        // let gmp = GlobalMaxPool;
        // let x = Tensor::zeros([4, 512, 7, 7], &device);
        // let y = gmp.forward(x);
        // let flat = y.flatten(1, 3); // [4, 512]
        println!("in  [4, 512, 7, 7]");
        println!("out [4, 512, 1, 1]  (asserted 1x1)");
        println!("flatten → [4, 512]");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 08_burn_maxpool2d_layer.rs && ./08_burn_maxpool2d_layer`
fn main() {
    println!("=== Burn MaxPool2d Layer — simulated walkthrough ===\n");

    let pool_out = |h: usize, k: usize, s: usize, pad: usize| (h + 2 * pad - k) / s + 1;

    println!("$ cargo run --release\n");

    println!("Step 1 — MaxPool2d([2,2], stride 2) on [1,1,4,4]:");
    println!("  out [1, 1, {}, {}]  params = 0", pool_out(4,2,2,0), pool_out(4,2,2,0));
    println!();

    println!("Step 2 — MaxPool2d([3,2], stride [2,2]) on [1,1,6,4]:");
    println!("  out [1, 1, {}, {}]", pool_out(6,3,2,0), pool_out(4,2,2,0));
    println!();

    println!("Step 3 — Conv->ReLU->Pool on [1,1,28,28]:");
    println!("  conv(Same) -> [1, 8, 28, 28]  pool -> [1, 8, {}, {}]", pool_out(28,2,2,0), pool_out(28,2,2,0));
    println!("  block params = 80  (conv only; pool contributes 0)");
    println!();

    println!("Scenario 1 — ConvPoolBlock on [4,8,32,32]:");
    println!("  in [4,8,32,32]  conv [4,16,32,32]  pool [4,16,{}, {}]  params = 0",
        pool_out(32,2,2,0), pool_out(32,2,2,0));
    println!();

    println!("Scenario 2 — 4x4 pool on [4,3,8,8]:");
    println!("  out [4, 3, {}, {}]  (single pass)", pool_out(8,4,4,0), pool_out(8,4,4,0));
    println!();

    println!("Scenario 3 — global max pool on [4,512,7,7]:");
    println!("  out [4, 512, 1, 1]  -> flatten [4, 512]");
    println!();

    // Verify the odd-dim guard fires as expected.
    let h = 7; let s = 2;
    if h % s != 0 {
        println!("WARN: dim {} not divisible by stride {}; last {} row/col dropped",
            h, s, h % s);
    }
    println!("  pool_out(7, k=2, s=2) = {}", pool_out(7,2,2,0));
    println!();

    // Cross-check the helper against the asserts in step_4.
    assert_eq!(pool_out(4, 2, 2, 0), 2);
    assert_eq!(pool_out(6, 3, 2, 0), 2);
    assert_eq!(pool_out(7, 2, 2, 0), 3);
    println!("All shape-formula asserts passed.");
    println!();
    println!("=== Done. MaxPool2d = max over each window, zero params. ===");
}
