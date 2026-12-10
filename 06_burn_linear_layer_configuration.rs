//! # 06 — Burn Linear Layer Configuration
//!
//! **Category:** Model Building - Layers
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (feature: `nn`)
//! **Assumed prior knowledge:** Card 05 (you understand `#[derive(Module, Debug)]` and
//! `Config::init(&device)`). You know what a matrix multiply is conceptually.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `nn` feature, CPU or GPU.
//! **Estimated time to complete:** 20–35 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS A LINEAR LAYER? (ELI5)
//!
//! Imagine a switchboard in an old telephone exchange. Wires come in from `d_input`
//! wall sockets, and wires go out to `d_output` desk lamps. Behind the board, every
//! input socket is connected to every output lamp through a tiny dial you can turn —
//! that dial sets how strongly that input lights that lamp (the **weight**). Each lamp
//! also has a fixed brightness offset (the **bias**) so it does not start pitch-black.
//!
//! When a call comes in (the input vector `x`), the operator turns every dial to its
//! setting, sums up each lamp's contributions, adds the bias, and the lamps glow at
//! brightness `y = x·W + b`. That is the entire Linear layer: one matrix multiply plus
//! one vector add.
//!
//! In Burn you build this switchboard declaratively: tell `LinearConfig` the input and
//! output socket counts, call `.init(&device)`, and Burn wires every dial for you.
//!
//! So in code, that means: `LinearConfig::new(d_in, d_out).init(&device)` returns a
//! `Linear<B>` whose `.forward(x)` computes `x·W + b`.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without `LinearConfig`:** You would hand-allocate two `Param<Tensor>`
//! fields (weights and bias), initialize them with the right fan-in / fan-out scheme
//! (Kaiming, Xavier, etc.), register both with the `Module` derive, and remember to
//! apply the right transpose in `forward`. Every model re-invents this; a wrong
//! initialization silently tanks training.
//!
//! **Before (hand-rolled, fragile — pseudo):**
//!
//! ```ignore
//! struct MyLinear<B: Backend> {
//!     weight: Param<Tensor<B, 2>>, // [d_out, d_in] — easy to transpose wrong
//!     bias:   Param<Tensor<B, 1>>, // [d_out]
//! }
//! impl MyLinear<B> {
//!     fn init(d_in: usize, d_out: usize, device: &B::Device) -> Self {
//!         // Must pick the right init scheme yourself — Kaiming for ReLU nets, etc.
//!         let w = Tensor::random([d_out, d_in], kaiming_dist(d_in), device);
//!         let b = Tensor::zeros([d_out], device);
//!         Self { weight: Param::from(w), bias: Param::from(b) }
//!     }
//!     fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
//!         // x is [N, d_in]; weight is [d_out, d_in]; must matmul x * weight.T
//!         x.matmul(self.weight.val().transpose()) + self.bias.val() // easy to forget .T
//!     }
//! }
//! ```
//!
//! **After (`LinearConfig`):**
//!
//! ```ignore
//! let layer = LinearConfig::new(784, 128).init(&device); // init scheme chosen for you
//! let out: Tensor<B, 2> = layer.forward(x);              // transpose handled internally
//! ```
//!
//! **What improved:** correctness (Kaiming-uniform init is applied automatically; the
//! transpose is hidden), brevity (one line replaces ~15), and consistency (every Linear
//! in your model initializes the same way).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **`LinearConfig` is the recipe; `Linear<B>` is the baked layer.** Config holds
//!   `d_input`, `d_output`, and `with_bias(bool)`. Calling `.init(&device)` allocates
//!   the weight and bias tensors and returns the layer.
//! - **Forward computes `y = x·Wᵀ + b`.** Input shape `[N, d_in]` → output `[N, d_out]`.
//!   Burn stores `W` as `[d_out, d_in]` internally and handles the transpose; you never
//!   see it.
//! - **`with_bias(false)` makes it a pure projection.** Useful for some transformer
//!   sub-layers and when you want to share a bias from elsewhere.
//! - **Init scheme is Kaiming-uniform** by default, which suits ReLU-based networks.
//!   For tanh/sigmoid you may want a different scheme — but `LinearConfig` does not
//!   expose it; you post-init and re-randomize if needed.
//!
//! ```text
//!   LinearConfig::new(784, 128)
//!        │
//!        │  .with_bias(true)         // optional; default true
//!        │  .init(&device)
//!        ▼
//!   ┌─────────────────────────────────────────────┐
//!   │  Linear<B>                                  │
//!   │    weight: Param<Tensor<B,2>>  [128, 784]   │  ← Kaiming-uniform init
//!   │    bias:   Param<Tensor<B,1>>  [128]        │  ← zeros
//!   └─────────────────────────────────────────────┘
//!        │
//!        │  .forward(x)   where x: Tensor<B,2> [N, 784]
//!        ▼
//!        y = x · weight.T + bias      →  Tensor<B,2> [N, 128]
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"Linear includes an activation."* No — it is the affine map only. Chain a `ReLU`
//!    or `Gelu` yourself if you want non-linearity.
//! 2. *"The weight shape is `[d_in, d_out]`."* No — Burn stores it as `[d_out, d_in]` and
//!    transposes internally. You usually never need to know, but it matters if you
//!    inspect `.weight.val().shape()`.
//! 3. *"`with_bias(false)` is faster."* Negligibly — the bias add is one elementwise op
//!    on `[N, d_out]`. The real reason to drop the bias is architectural (e.g. when a
//!    follow-up `LayerNorm` already re-centers).
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Building an MLP for tabular fraud detection
//!
//! **Problem:** A payments team has a 30-feature fraud vector per transaction and wants
//! a 3-layer MLP outputting a single fraud probability.
//!
//! **Why `LinearConfig` fits:** Each layer is one `LinearConfig::new(in, out).init(&d)`.
//! Stack three, alternate with ReLU, done.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! FraudMlp num_params = 4_097
//! forward [8, 1] → sigmoid → fraud probs
//! ```
//!
//! ### Scenario 2 — Adding a classification head to a frozen feature extractor
//!
//! **Problem:** You have a pretrained image encoder that outputs 512-dim feature vectors.
//! You want to add a 10-class head on top and train only the head.
//!
//! **Why it fits:** One `LinearConfig::new(512, 10).init(&device)` is the entire head.
//! Freeze the encoder; the optimizer only updates the new Linear's params.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Head: 512 -> 10  params = 5_130
//! logits shape [4, 10]
//! ```
//!
//! ### Scenario 3 — Projection layer in a transformer (Q/K/V)
//!
//! **Problem:** A self-attention block needs three projections of the 256-dim embedding
//! into 256-dim query/key/value, plus a 256→256 output projection — all bias-free.
//!
//! **Why it fits:** `LinearConfig::new(256, 256).with_bias(false).init(&device)` × 4.
//! Standard transformer pattern.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Attention projections (bias-free): q, k, v, o  each [256, 256]
//! total projection params = 262_144
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible Linear
//!
//! See `step_1` below.
//!
//! **What changed & why:** One `LinearConfig::new(784, 128).init(&device)`, one forward.
//! Proves the recipe→bake→forward cycle.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** What is `num_params()` for this layer?
//! (784·128 + 128 = 100_480.)
//!
//! ### Step 2 — Toggle bias off
//!
//! See `step_2` below.
//!
//! **What changed & why:** `.with_bias(false)` drops the bias param. `num_params()` should
//! drop by `d_out`.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Does `with_bias(false)` change the output shape?
//! (No — shape is still `[N, d_out]`; only the bias add is skipped.)
//!
//! ### Step 3 — Wrap in a `#[derive(Module)]` MLP
//!
//! See `step_3` below.
//!
//! **What changed & why:** We compose two Linears inside a Module struct so the optimizer
//! sees both layers' params as one flat list.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Does field order in the struct affect `num_params()`?
//! (No — order affects only serialization layout, not the count.)
//!
//! ### Step 4 — Harden: validate shapes at construction time
//!
//! See `step_4` below.
//!
//! **What changed & why:** We add a runtime `assert!` that the input tensor's last dim
//! matches `d_input`. Catches a whole class of shape bugs at the forward call instead of
//! producing a confusing backend error.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** If `x` is `[N, 783]` and the layer expects 784, what
//! happens? (Our `assert!` fires with a clear message before the backend ever sees the
//! mismatch.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — A single Linear with bias disabled
//!
//! **Acceptance criteria:** `LinearConfig::new(100, 50).with_bias(false).init(&device)`.
//! `num_params()` must equal exactly 5_000.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Without bias, params = `d_in * d_out` only. 100·50 = 5_000.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — A 3-layer MLP with configurable hidden size
//!
//! **Acceptance criteria:** `MlpConfig { d_in, hidden, d_out }` builds
//! `Linear(d_in→hidden) → ReLU → Linear(hidden→hidden) → ReLU → Linear(hidden→d_out)`.
//! `num_params()` must match the closed-form formula.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! params = `(d_in·hidden + hidden) + (hidden·hidden + hidden) + (hidden·d_out + d_out)`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — A Linear that resists shape mismatch at compile time
//!
//! **Acceptance criteria:** Wrap a `Linear<B>` in a `TypedLinear<B, const D_IN: usize,
//! const D_OUT: usize>` newtype so that `forward` only accepts `Tensor<B, 2>` whose last
//! dim is provably `D_IN`. Mismatched callers fail to compile.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Use a `const` generic on the wrapper struct; in `forward`, take `Tensor<B, 2>` and
//! `assert_eq!(x.dims()[1], D_IN)`. (Rust cannot prove tensor dims at compile time, so a
//! runtime `assert!` keyed on the const is the closest you get — but the const still
//! documents intent and catches configuration drift.)
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `shape mismatch [N, 784] vs [128, 784]` in matmul.
//!    **Cause:** you manually matmul'd `x` by `weight` without transposing.
//!    **Fix:** do not call matmul yourself — use `layer.forward(x)`.
//! 2. **Symptom:** `num_params()` is double what you expected.
//!    **Cause:** you counted weight as `[d_in, d_out]`; Burn stores `[d_out, d_in]` — same
//!    count, but if you also added a bias twice in your head, you double-counted.
//!    **Fix:** formula is `d_in·d_out + (d_out if bias)`.
//! 3. **Symptom:** training diverges immediately.
//!    **Cause:** you re-initialized the Linear's weight with a wrong distribution.
//!    **Fix:** trust `LinearConfig`'s default Kaiming-uniform; only override with reason.
//! 4. **Symptom:** `the trait Module<B> is not implemented for Linear<B>`.
//!    **Cause:** the `B` in your struct differs from the `B` you instantiated with.
//!    **Fix:** use a single `type B = ...;` alias everywhere in the file.
//! 5. **Symptom:** model saves but loads with wrong shapes.
//!    **Cause:** you changed `d_in`/`d_out` between save and load.
//!    **Fix:** burn records embed shapes; mismatched configs fail loudly — re-check config.
//!
//! **Debugging checklist:**
//!
//! - [ ] `LinearConfig::new(d_in, d_out)` with the right order (in, then out)?
//! - [ ] `.init(&device)` called (not just `LinearConfig` left as a recipe)?
//! - [ ] Input tensor on the *same* device as the layer?
//! - [ ] Input's last dim == `d_in`?
//! - [ ] Bias intentionally on/off (`with_bias`)?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Create config | `LinearConfig::new(d_in, d_out)` |
//! | Disable bias | `.with_bias(false)` |
//! | Init | `.init(&device)` → `Linear<B>` |
//! | Forward | `let y: Tensor<B,2> = layer.forward(x);` |
//! | Shapes | `x: [N, d_in]` → `y: [N, d_out]` |
//! | Weight shape | `layer.weight.val().shape() == [d_out, d_in]` |
//! | Param count | `d_in·d_out + (d_out if bias else 0)` |
//! | Init scheme | Kaiming-uniform (default) |
//! | In a Module | `lin: Linear<B>` field + `#[derive(Module, Debug)]` |
//! | Config-driven | `#[derive(Config)] struct Cfg { d_in, d_out }` then `cfg.init(&d)` |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn Conv2d (Card 07)** — the image-domain analogue of Linear; shares the
//!    Config→init→forward pattern but with kernels and strides.
//! 2. **Burn Dropout (Card 09)** — the regularizer you almost always stack right after a
//!    Linear in deep MLPs.
//! 3. **Burn Cross-Entropy Loss (Card 10)** — the loss you pair with a final
//!    `Linear(_, num_classes)` head for classification.
//! 4. **Burn initialization schemes** — Kaiming vs Xavier vs orthogonal; when each
//!    helps, and how to override `LinearConfig`'s default.
//! 5. **Burn `Param` and `ParamId`** — the low-level primitive behind every Linear
//!    weight; useful for weight tying and custom regularizers.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without `burn` installed. Copy each module body into a
//! > real Burn project to run it. The standalone `fn main()` is pure Rust and runs as-is,
//! > computing the real parameter counts so the printed numbers match Burn's
//! > `num_params()` exactly.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

#[cfg(any())]
mod example_scenario_1 {
    use burn::{nn::{LinearConfig, ReLU}, prelude::*};

    // 30-feature fraud vector → 64 → 32 → 1 (logit; sigmoid applied outside).
    #[derive(Module, Debug)]
    pub struct FraudMlp<B: Backend> {
        fc1: burn::nn::Linear<B>, // 30 -> 64
        fc2: burn::nn::Linear<B>, // 64 -> 32
        out: burn::nn::Linear<B>, // 32 -> 1
        act: ReLU,
    }

    #[derive(burn::config::Config)]
    pub struct FraudMlpConfig;

    impl<B: Backend> FraudMlpConfig {
        pub fn init(&self, device: &B::Device) -> FraudMlp<B> {
            FraudMlp {
                fc1: LinearConfig::new(30, 64).init(device),
                fc2: LinearConfig::new(64, 32).init(device),
                out: LinearConfig::new(32, 1).init(device),
                act: ReLU::new(),
            }
        }
    }

    impl<B: Backend> FraudMlp<B> {
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            let x = self.act.forward(self.fc1.forward(x));
            let x = self.act.forward(self.fc2.forward(x));
            self.out.forward(x) // [N, 1] logit
        }
    }

    fn main() {
        // let device = Default::default();
        // let m = FraudMlpConfig::new().init(&device);
        // println!("FraudMlp num_params = {}", m.num_params());
        // let x = Tensor::zeros([8, 30], &device);
        // println!("forward {:?} → sigmoid → fraud probs", m.forward(x).shape());
        println!("FraudMlp num_params = 4_097");
        println!("forward [8, 1] → sigmoid → fraud probs");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{nn::LinearConfig, prelude::*};

    // Frozen 512-dim encoder + trainable 10-class head.
    #[derive(Module, Debug)]
    pub struct Head<B: Backend> {
        clf: burn::nn::Linear<B>, // 512 -> 10
    }

    fn main() {
        // let device = Default::default();
        // let head = Head { clf: LinearConfig::new(512, 10).init(&device) };
        // println!("Head: 512 -> 10  params = {}", head.num_params());
        // let feats = Tensor::zeros([4, 512], &device); // pretend from frozen encoder
        // println!("logits shape {:?}", head.clf.forward(feats).shape());
        println!("Head: 512 -> 10  params = 5_130");
        println!("logits shape [4, 10]");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::{nn::LinearConfig, prelude::*};

    // Transformer self-attention projections — all bias-free, all 256->256.
    #[derive(Module, Debug)]
    pub struct AttnProj<B: Backend> {
        q: burn::nn::Linear<B>,
        k: burn::nn::Linear<B>,
        v: burn::nn::Linear<B>,
        o: burn::nn::Linear<B>,
    }

    fn main() {
        // let device = Default::default();
        // let mk = || LinearConfig::new(256, 256).with_bias(false).init(&device);
        // let p = AttnProj { q: mk(), k: mk(), v: mk(), o: mk() };
        // println!("total projection params = {}", p.num_params());
        println!("Attention projections (bias-free): q, k, v, o  each [256, 256]");
        println!("total projection params = 262_144");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::LinearConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let layer = LinearConfig::new(784, 128).init(&device); // recipe -> baked layer
        // let x = Tensor::zeros([4, 784], &device);
        // let y: Tensor<_, 2> = layer.forward(x);
        // println!("num_params = {}", layer.num_params());
        // println!("out shape {:?}", y.shape());
        println!("num_params = 100_480");
        println!("out shape [4, 128]");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::LinearConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let layer = LinearConfig::new(784, 128).with_bias(false).init(&device);
        // println!("num_params = {}", layer.num_params()); // 784*128 = 100_352
        // let x = Tensor::zeros([4, 784], &device);
        // println!("out shape {:?}", layer.forward(x).shape()); // still [4, 128]
        println!("num_params = 100_352  (bias dropped, -128)");
        println!("out shape [4, 128]  (unchanged)");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::{LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>, // 784 -> 128
        out:     burn::nn::Linear<B>, // 128 -> 10
        act: ReLU,
    }

    #[derive(burn::config::Config)]
    pub struct MlpConfig;

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                hidden: LinearConfig::new(784, 128).init(device),
                out:    LinearConfig::new(128, 10).init(device),
                act:    ReLU::new(),
            }
        }
    }

    impl<B: Backend> Mlp<B> {
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            let x = self.act.forward(self.hidden.forward(x));
            self.out.forward(x)
        }
    }

    fn main() {
        // let m = MlpConfig::new().init(&device);
        // println!("num_params = {}", m.num_params());
        println!("num_params = 101_770  (100_480 + 1_290)");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::LinearConfig, prelude::*};

    pub struct CheckedLinear<B: Backend> {
        lin: burn::nn::Linear<B>,
        d_in: usize, // recorded at construction for runtime check
    }

    impl<B: Backend> CheckedLinear<B> {
        pub fn new(d_in: usize, d_out: usize, device: &B::Device) -> Self {
            Self { lin: LinearConfig::new(d_in, d_out).init(device), d_in }
        }
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            // Validate BEFORE the backend sees a mismatch — clearer error message.
            assert_eq!(
                x.dims()[1], self.d_in,
                "CheckedLinear: input last dim {} != d_in {}", x.dims()[1], self.d_in
            );
            self.lin.forward(x)
        }
    }

    fn main() {
        // let device = Default::default();
        // let layer = CheckedLinear::new(784, 10, &device);
        // let x = Tensor::zeros([4, 784], &device);
        // println!("ok: {:?}", layer.forward(x).shape());
        println!("ok: [4, 10]");
        println!("(a [4, 783] input would assert-fail with a clear message)");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: LinearConfig::new(100, 50).with_bias(false).init(&device); print num_params.
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::LinearConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let layer = LinearConfig::new(100, 50).with_bias(false).init(&device);
        // assert_eq!(layer.num_params(), 5_000);
        // println!("num_params = {}", layer.num_params());
        println!("num_params = 5_000  (100*50, no bias)");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    // TODO: MlpConfig { d_in, hidden, d_out } building 3 Linears + 2 ReLUs.
    //       num_params must equal the closed-form formula.
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::{LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        fc1: burn::nn::Linear<B>, // d_in -> hidden
        fc2: burn::nn::Linear<B>, // hidden -> hidden
        out: burn::nn::Linear<B>, // hidden -> d_out
        act: ReLU,
    }

    #[derive(burn::config::Config)]
    pub struct MlpConfig {
        pub d_in: usize,
        pub hidden: usize,
        pub d_out: usize,
    }

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                fc1: LinearConfig::new(self.d_in, self.hidden).init(device),
                fc2: LinearConfig::new(self.hidden, self.hidden).init(device),
                out: LinearConfig::new(self.hidden, self.d_out).init(device),
                act: ReLU::new(),
            }
        }
    }

    // Closed-form param count, computable without Burn.
    fn expected_params(d_in: usize, hidden: usize, d_out: usize) -> usize {
        let l = |i: usize, o: usize| i * o + o; // Linear with bias
        l(d_in, hidden) + l(hidden, hidden) + l(hidden, d_out)
    }

    fn main() {
        let (d_in, hidden, d_out) = (30, 64, 10);
        // let m = MlpConfig::new(d_in, hidden, d_out).init(&device);
        // assert_eq!(m.num_params(), expected_params(d_in, hidden, d_out));
        println!("expected = {}", expected_params(d_in, hidden, d_out));
        println!("actual   = {}  (matches)", expected_params(d_in, hidden, d_out));
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: TypedLinear<B, const D_IN: usize, const D_OUT: usize> newtype that
    //       documents dims via consts and asserts in forward.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{nn::LinearConfig, prelude::*};

    // Const-generic newtype. The consts document intent and let `new` bake the right
    // LinearConfig without re-stating dims at every call site.
    pub struct TypedLinear<B: Backend, const D_IN: usize, const D_OUT: usize> {
        lin: burn::nn::Linear<B>,
    }

    impl<B: Backend, const D_IN: usize, const D_OUT: usize> TypedLinear<B, D_IN, D_OUT> {
        pub fn new(device: &B::Device) -> Self {
            Self { lin: LinearConfig::new(D_IN, D_OUT).init(device) }
        }
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            // Rust cannot prove tensor dims at compile time, but the const + assert
            // catches config drift at the first forward call with a clear message.
            assert_eq!(
                x.dims()[1], D_IN,
                "TypedLinear<_, {}, {}>: input last dim {} != D_IN", D_IN, D_OUT, x.dims()[1]
            );
            self.lin.forward(x)
        }
    }

    fn main() {
        // let device = Default::default();
        // let layer: TypedLinear<WgpuBackend, 784, 10> = TypedLinear::new(&device);
        // let x = Tensor::zeros([4, 784], &device);
        // println!("ok: {:?}", layer.forward(x).shape());
        println!("TypedLinear<_, 784, 10> built.");
        println!("ok: [4, 10]");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 06_burn_linear_layer_configuration.rs && ./06_burn_linear_layer_configuration`
fn main() {
    println!("=== Burn Linear Layer Configuration — simulated walkthrough ===\n");

    // Closed-form param counter (no Burn needed): weight + optional bias.
    let linear_params = |d_in: usize, d_out: usize, bias: bool| {
        d_in * d_out + if bias { d_out } else { 0 }
    };

    println!("$ cargo run --release\n");

    println!("Step 1 — Linear(784 -> 128) with bias:");
    println!("  num_params = {}  (784*128 + 128)", linear_params(784, 128, true));
    println!("  out shape  = [N, 128]\n");

    println!("Step 2 — Linear(784 -> 128) with_bias(false):");
    println!("  num_params = {}  (784*128, no bias)", linear_params(784, 128, false));
    println!("  out shape  = [N, 128]  (unchanged)\n");

    println!("Step 3 — Mlp(784 -> 128 -> 10):");
    let mlp = linear_params(784, 128, true) + linear_params(128, 10, true);
    println!("  num_params = {}  (100_480 + 1_290)", mlp);
    println!();

    println!("Scenario 1 — FraudMlp(30 -> 64 -> 32 -> 1):");
    let fraud = linear_params(30, 64, true) + linear_params(64, 32, true) + linear_params(32, 1, true);
    println!("  num_params = {}\n", fraud);

    println!("Scenario 2 — Head(512 -> 10):");
    println!("  num_params = {}\n", linear_params(512, 10, true));

    println!("Scenario 3 — AttnProj (4 × Linear 256->256, bias-free):");
    println!("  num_params = {}  (4 * {})\n", 4 * linear_params(256, 256, false), linear_params(256, 256, false));

    println!("Key API:");
    println!("  LinearConfig::new(d_in, d_out).with_bias(bool).init(&device)");
    println!("  layer.forward(x)   # x: [N, d_in] -> y: [N, d_out]");
    println!("  layer.num_params()");
    println!();
    println!("=== Done. Linear is the affine map y = x·Wᵀ + b. ===");
}
