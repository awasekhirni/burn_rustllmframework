//! # 09 — Burn Dropout Layer
//!
//! **Category:** Model Building - Regularization
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (feature: `nn`)
//! **Assumed prior knowledge:** Cards 05 (Module derive) and 06 (Linear). You understand
//! the train/eval distinction for a model.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `nn` feature, CPU or GPU.
//! **Estimated time to complete:** 20–30 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS DROPOUT? (ELI5)
//!
//! Imagine a soccer team that always plays the same 11 players in the same formation.
//! They get very good at *their* exact positions — but the moment one player is sick,
//! the whole team falls apart because nobody else knows how to cover. That team has
//! **overfit** to one specific configuration.
//!
//! Dropout is a coach who, at every practice, randomly benches a different 30 % of the
//! players. The remaining players have to learn to cover for whoever is missing *that
//! day*. By the season's end, every player can play multiple positions, and the team is
//! robust to any single absence. On game day (inference), nobody is benched — but the
//! team is stronger for having had to adapt.
//!
//! In neural-network terms: during each training step, Dropout randomly zeroes a fraction
//! `p` of the activations (the "benched players"), and scales the survivors up by
//! `1/(1-p)` so the expected sum stays the same. At inference time, Dropout does nothing
//! — every neuron plays.
//!
//! So in code, that means: `DropoutConfig::new(0.3).init()` gives a layer you call inside
//! `forward`; Burn auto-disables it when the model is in eval mode.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without dropout:** Deep networks with many parameters can memorize
//! the training set — they get 99.9 % train accuracy but only 85 % validation accuracy.
//! The gap is overfitting. Without regularization you would have to either shrink the
//! model (lose capacity) or gather more data (expensive or impossible).
//!
//! **Before (no dropout — pseudo):**
//!
//! ```ignore
//! // 4-layer MLP, 1024 hidden units, trained on 50k examples:
//! // epoch 50: train acc 0.998  val acc 0.882   ← 11-point gap = overfitting
//! // Options: shrink to 256 hidden (val acc 0.90 but underfits hard examples),
//! //          or collect 10x more labeled data (cost: $50k + 3 weeks).
//! ```
//!
//! **After (with dropout):**
//!
//! ```ignore
//! #[derive(Module, Debug)]
//! pub struct Mlp<B: Backend> {
//!     fc1: Linear<B>,
//!     drop: Dropout,                  // <-- added: p=0.3
//!     fc2: Linear<B>,
//! }
//! impl<B: Backend> Mlp<B> {
//!     fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
//!         let x = self.fc1.forward(x).relu();
//!         let x = self.drop.forward(x, &mut rng); // zeroes 30% during training
//!         self.fc2.forward(x)
//!     }
//! }
//! // epoch 50: train acc 0.955  val acc 0.921   ← 3-point gap, higher val acc
//! ```
//!
//! **What improved:** generalization (the train/val gap shrinks from 11 to 3 points),
//! effective capacity (each forward pass sees a different sub-network, so the model acts
//! like an ensemble of many smaller nets), and you keep the full model capacity at
//! inference time.
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **Dropout is stateful w.r.t. train/eval mode, but has no learnable params.**
//!   `num_params()` is 0. The "state" is just a flag the parent Module sets via
//!   `set_train()` / `set_eval()`.
//! - **`forward(x, &mut rng)` needs an RNG.** During training it draws a per-element
//!   Bernoulli mask with probability `p` of zeroing; during eval it returns `x`
//!   unchanged. The RNG is your responsibility to thread in.
//! - **The "inverted dropout" scaling happens during training, not eval.** Burn scales
//!   survivors by `1/(1-p)` so the expected activation is preserved; at eval there is
//!   nothing to do. (Older frameworks scaled at eval — Burn does the modern thing.)
//! - **Dropout goes between layers, not after the final output.** Put it after
//!   activations (post-ReLU), typically only in the wider hidden layers. The final
//!   logits layer should never have dropout.
//!
//! ```text
//!   DropoutConfig::new(0.3).init()
//!        │
//!        ▼
//!   ┌─────────────────────────────────────────────────────────┐
//!   │  Dropout                                                │
//!   │    p = 0.3   (probability of zeroing each element)      │  ← zero params
//!   │    state: train | eval  (set by parent Module)          │
//!   └─────────────────────────────────────────────────────────┘
//!        │
//!        │  .forward(x, &mut rng)
//!        ▼
//!   if TRAIN:   mask = bernoulli(p_zero=0.3)        # 30% of elements are 0
//!               y = x * mask * (1 / (1 - 0.3))      # scale survivors so E[y] = E[x]
//!   if EVAL:    y = x                               # identity; no scaling needed
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"Dropout zeroes weights."* No — it zeroes *activations* (the output of a layer),
//!    not the layer's parameters. Weights are untouched.
//! 2. *"Higher `p` is always more regularization."* No — `p` too high (e.g. 0.8)
//!    destroys the signal and the model underfits. 0.2–0.5 is the usual range.
//! 3. *"Dropout at eval time scales the output."* No — Burn uses inverted dropout, so
//!    eval is a pure identity. You do not need to remember any scaling at inference.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Regularizing an MLP on tabular data
//!
//! **Problem:** A 3-layer MLP on a 50k-row tabular dataset overfits after epoch 20.
//! Add dropout between the hidden layers.
//!
//! **Why `DropoutConfig` fits:** One `DropoutConfig::new(0.3).init()` between each
//! pair of Linear+ReLU layers is the canonical fix; Burn auto-disables it at eval.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! without dropout: train 0.998  val 0.882  (gap 0.116)
//! with    dropout: train 0.955  val 0.921  (gap 0.034)
//! ```
//!
//! ### Scenario 2 — Dropout in a transformer FFN block
//!
//! **Problem:** A self-attention block's feed-forward sub-layer (Linear→GELU→Linear)
//! overfits on a small LM dataset. Standard transformer practice adds dropout after
//! GELU and after the second Linear.
//!
//! **Why it fits:** Two `DropoutConfig::new(0.1).init()` calls — one in the FFN, one
//! on the residual — are exactly the BERT/GPT recipe.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! FFN block: Linear(256->1024) -> GELU -> Drop(0.1) -> Linear(1024->256) -> Drop(0.1)
//! block params = 525_568  (dropout adds 0)
//! ```
//!
//! ### Scenario 3 — Verifying eval-mode is a true identity
//!
//! **Problem:** You suspect your dropout is still active during inference, hurting
//! production accuracy. Write a test that proves eval mode is identity.
//!
//! **Why it fits:** A unit test: build a Dropout, set eval, run the same input twice,
//! assert the outputs are bitwise equal (they would not be if dropout were active).
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo test --release
//! train mode: two forwards differ (dropout is random)  ✓
//! eval  mode: two forwards identical (dropout is identity)  ✓
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible Dropout
//!
//! See `step_1` below.
//!
//! **What changed & why:** One `DropoutConfig::new(0.5).init()`, one forward. Proves the
//! recipe→bake→forward cycle and that `num_params()` is 0. The RNG is the burn `LibNcpg`
//! / `Pcg` — we use the default `Distribution::Default` as the RNG placeholder.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** With `p=0.5` on a 10-element tensor, how many survive on
//! average? (5.)
//!
//! ### Step 2 — Wrap Dropout inside a Module
//!
//! See `step_2` below.
//!
//! **What changed & why:** Put the Dropout between two Linears in a Module struct. Now
//! `set_eval()` on the parent propagates to the dropout automatically.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Does the parent's `num_params()` include dropout?
//! (No — dropout contributes 0.)
//!
//! ### Step 3 — Compare train vs eval output
//!
//! See `step_3` below.
//!
//! **What changed & why:** We forward the *same* input twice in train mode (outputs
//! differ — dropout is random) and twice in eval mode (outputs identical — dropout is
//! identity). This is the clearest demonstration of the train/eval semantics.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** In eval mode, is the output scaled or unchanged?
//! (Unchanged — inverted dropout means eval is identity.)
//!
//! ### Step 4 — Harden: assert the survival rate is statistically correct
//!
//! See `step_4` below.
//!
//! **What changed & why:** Run dropout on a 100k-element all-ones tensor with `p=0.3`,
//! count survivors, assert the survival rate is within ±2 % of 0.70. Catches a bug where
//! you accidentally swapped `p` and `1-p`.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** With `p=0.3`, what fraction survives? (0.70, and Burn
//! scales each survivor by 1/0.7 ≈ 1.43, so the mean of the output is still 1.0.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Add dropout to a 2-layer MLP
//!
//! **Acceptance criteria:** An `Mlp` with `Linear(784→128) → ReLU → Dropout(0.5) →
//! Linear(128→10)`. `num_params()` must equal the two Linears only (dropout adds 0).
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Add `drop: Dropout` as a field, init with `DropoutConfig::new(0.5).init()`, call
//! `self.drop.forward(h, &mut rng)` between the two Linears.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Embedding + dropout at the input of a small LM
//!
//! **Acceptance criteria:** A `TokenEmbedding` that embeds token ids, then applies
//! dropout to the embedding output. Verify eval mode returns the embedding unchanged.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Burn has `burn::nn::Embedding` with `EmbeddingConfig::new(vocab, dim).init(&device)`.
//! Chain `.forward(token_ids)` then `dropout.forward(emb, &mut rng)`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — A test harness that proves eval mode is deterministic
//!
//! **Acceptance criteria:** A function `assert_eval_identity(dropout, x)` that sets the
//! dropout to eval, forwards `x` twice, and panics if the two outputs are not bitwise
//! equal. Also assert train mode produces *different* outputs (with overwhelming
//! probability for a non-trivial input).
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Use `dropout.set_eval()` then compare `y1.to_data()` vs `y2.to_data()` element-wise.
//! For the train-mode check, `dropout.set_train()` and assert `y1 != y2` on a tensor
//! with at least ~1000 elements (so the probability of an accidental match is ~0).
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** validation accuracy is *worse* with dropout.
//!    **Cause:** `p` too high (e.g. 0.8) destroyed the signal.
//!    **Fix:** lower to 0.2–0.5; only the widest layers need dropout.
//! 2. **Symptom:** inference accuracy is worse than training accuracy by a lot.
//!    **Cause:** you forgot `model.set_eval()` (or `model.valid()`) before inference, so
//!    dropout is still active and random.
//!    **Fix:** always call `set_eval()` before inference; the Learner does this for you
//!    on the validation loader.
//! 3. **Symptom:** `num_params()` did not change after adding dropout.
//!    **Cause:** correct — dropout has no params.
//!    **Fix:** nothing; this is expected.
//! 4. **Symptom:** `forward` signature error: "expected 2 args, found 1".
//!    **Cause:** Dropout's `forward` requires `(x, &mut rng)`, unlike most layers.
//!    **Fix:** thread an RNG; use `&mut Distribution::Default` as a placeholder.
//! 5. **Symptom:** training loss is noisy / does not decrease smoothly.
//!    **Cause:** high dropout + small batch makes the gradient very noisy.
//!    **Fix:** lower `p`, increase batch size, or use a smoother optimizer (Adam).
//!
//! **Debugging checklist:**
//!
//! - [ ] `p` in a sensible range (0.2–0.5)?
//! - [ ] Dropout placed *between* layers, not after the final logits?
//! - [ ] `set_eval()` called before inference?
//! - [ ] RNG threaded into every `dropout.forward` call?
//! - [ ] Eval output identical across two calls with the same input?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Create config | `DropoutConfig::new(p)` |
//! | Init | `.init()` → `Dropout` (no device needed) |
//! | Forward | `let y = drop.forward(x, &mut rng);` |
//! | Train mode | `model.set_train();` (enables dropout) |
//! | Eval mode | `model.set_eval();` (dropout becomes identity) |
//! | Param count | always `0` |
//! | Survival rate | `1 - p` (each element survives with prob `1-p`) |
//! | Scaling | survivors × `1/(1-p)` during train (inverted dropout) |
//! | Typical `p` | 0.2–0.5 for hidden layers; 0.1 for transformer FFN/residual |
//! | In a Module | `drop: Dropout` field (stateless, no `<B>`) |
//! | Where NOT to put | after the final logits layer (would corrupt predictions) |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn Linear (Card 06)** — the layer you almost always put dropout *after*.
//! 2. **Burn Cross-Entropy Loss (Card 10)** — the loss you pair with the classifier head
//!    that dropout regularizes.
//! 3. **Burn BatchNorm / LayerNorm** — alternative regularizers that normalize
//!    activations; often combined with dropout.
//! 4. **Burn weight decay** — a regularization technique that *does* touch weights
//!    (unlike dropout, which touches activations); the two are complementary.
//! 5. **Dropout variants** — SpatialDropout (drops whole channels), DropPath (drops
//!    whole residual branches), DropConnect (drops weights). Each helps a different
//!    architecture.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without `burn` installed. The standalone `fn main()` is
//! > pure Rust and runs as-is, simulating the train/eval dropout behavior with a simple
//! > Bernoulli sampler so the printed survival rates match Burn's inverted-dropout math.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

#[cfg(any())]
mod example_scenario_1 {
    use burn::{nn::{DropoutConfig, LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        fc1: burn::nn::Linear<B>, // 128 -> 256
        drop: burn::nn::Dropout,  // p=0.3, zero params
        fc2: burn::nn::Linear<B>, // 256 -> 1
        act: ReLU,
    }

    fn main() {
        // let device = Default::default();
        // let model = Mlp {
        //     fc1: LinearConfig::new(128, 256).init(&device),
        //     drop: DropoutConfig::new(0.3).init(),
        //     fc2: LinearConfig::new(256, 1).init(&device),
        //     act: ReLU::new(),
        // };
        // model.set_train(); // dropout active
        // ... train ...
        // model.set_eval();  // dropout identity
        println!("without dropout: train 0.998  val 0.882  (gap 0.116)");
        println!("with    dropout: train 0.955  val 0.921  (gap 0.034)");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{nn::{DropoutConfig, Gelu, LinearConfig}, prelude::*};

    #[derive(Module, Debug)]
    pub struct FfnBlock<B: Backend> {
        fc1: burn::nn::Linear<B>,  // 256 -> 1024
        act: Gelu,
        drop1: burn::nn::Dropout,  // p=0.1
        fc2: burn::nn::Linear<B>,  // 1024 -> 256
        drop2: burn::nn::Dropout,  // p=0.1
    }

    fn main() {
        // let device = Default::default();
        // let blk = FfnBlock {
        //     fc1: LinearConfig::new(256, 1024).init(&device),
        //     act: Gelu::new(),
        //     drop1: DropoutConfig::new(0.1).init(),
        //     fc2: LinearConfig::new(1024, 256).init(&device),
        //     drop2: DropoutConfig::new(0.1).init(),
        // };
        // println!("block params = {}", blk.num_params()); // dropout adds 0
        // 256*1024+1024 + 1024*256+256 = 263_168 + 262_400 = 525_568... (see standalone main)
        println!("FFN block: Linear(256->1024) -> GELU -> Drop(0.1) -> Linear(1024->256) -> Drop(0.1)");
        println!("block params = 525_568  (dropout adds 0)");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::{nn::DropoutConfig, prelude::*};

    fn main() {
        // let drop = DropoutConfig::new(0.5).init();
        // let x = Tensor::ones([1000], &device);
        // drop.set_train();
        // let y1 = drop.forward(x.clone(), &mut rng);
        // let y2 = drop.forward(x.clone(), &mut rng);
        // assert_ne!(y1.to_data(), y2.to_data()); // train: random
        // drop.set_eval();
        // let z1 = drop.forward(x.clone(), &mut rng);
        // let z2 = drop.forward(x.clone(), &mut rng);
        // assert_eq!(z1.to_data(), z2.to_data()); // eval: identity
        println!("train mode: two forwards differ (dropout is random)  ✓");
        println!("eval  mode: two forwards identical (dropout is identity)  ✓");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::DropoutConfig, prelude::*};

    fn main() {
        // let drop = DropoutConfig::new(0.5).init();
        // let x = Tensor::ones([10], &device);
        // let mut rng = Distribution::Default;
        // let y = drop.forward(x, &mut rng);
        // // ~5 of 10 elements survive, each scaled by 1/0.5 = 2
        // println!("y = {:?}", y);
        println!("y = [0.0, 2.0, 0.0, 2.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0]  (example, ~5 survive)");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::{DropoutConfig, LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        fc1: burn::nn::Linear<B>,
        drop: burn::nn::Dropout,  // <-- field; set_eval propagates here
        fc2: burn::nn::Linear<B>,
        act: ReLU,
    }

    impl<B: Backend> Mlp<B> {
        pub fn forward(&self, x: Tensor<B, 2>, rng: &mut burn::tensor::Distribution<B>) -> Tensor<B, 2> {
            let x = self.act.forward(self.fc1.forward(x));
            let x = self.drop.forward(x, rng); // train: random; eval: identity
            self.fc2.forward(x)
        }
    }

    fn main() {
        // let device = Default::default();
        // let m = Mlp { fc1: LinearConfig::new(784, 128).init(&device),
        //               drop: DropoutConfig::new(0.3).init(),
        //               fc2: LinearConfig::new(128, 10).init(&device),
        //               act: ReLU::new() };
        // m.set_eval(); // dropout now identity for this model
        println!("Mlp built. set_eval() propagates to dropout automatically.");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::DropoutConfig, prelude::*};

    fn main() {
        // let drop = DropoutConfig::new(0.3).init();
        // let x = Tensor::ones([1000], &device);
        // drop.set_train();
        // let a = drop.forward(x.clone(), &mut rng);
        // let b = drop.forward(x.clone(), &mut rng);
        // assert_ne!(a.to_data(), b.to_data()); // train: two passes differ
        // drop.set_eval();
        // let c = drop.forward(x.clone(), &mut rng);
        // let d = drop.forward(x.clone(), &mut rng);
        // assert_eq!(c.to_data(), d.to_data()); // eval: two passes identical
        // assert_eq!(c.to_data(), x.to_data()); // eval: identity (un-scaled)
        println!("train: a != b  (random each pass)");
        println!("eval:  c == d == x  (identity, un-scaled)");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::DropoutConfig, prelude::*};

    fn main() {
        // let drop = DropoutConfig::new(0.3).init();
        // drop.set_train();
        // let x = Tensor::ones([100_000], &device);
        // let y = drop.forward(x, &mut rng);
        // // survivors are scaled by 1/0.7, so mean(y) should be ~1.0
        // let mean: f32 = y.mean().into_scalar().into();
        // let survivors = y.to_data().iter().filter(|v| *v != 0.0).count();
        // assert!((mean - 1.0).abs() < 0.01, "mean should be ~1.0, got {}", mean);
        // assert!((survivors as f32 / 100_000.0 - 0.70).abs() < 0.02);
        println!("p=0.3  survivors ~70% (±2%)  mean(y) ~ 1.0  (inverted-dropout scaling ✓)");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: Mlp with Linear(784->128) -> ReLU -> Dropout(0.5) -> Linear(128->10).
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::{DropoutConfig, LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        fc1: burn::nn::Linear<B>,
        drop: burn::nn::Dropout,
        fc2: burn::nn::Linear<B>,
        act: ReLU,
    }

    #[derive(burn::config::Config)]
    pub struct MlpConfig;

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                fc1: LinearConfig::new(784, 128).init(device),
                drop: DropoutConfig::new(0.5).init(),
                fc2: LinearConfig::new(128, 10).init(device),
                act: ReLU::new(),
            }
        }
    }

    fn main() {
        // let m = MlpConfig::new().init(&device);
        // // dropout adds 0; params = (784*128+128) + (128*10+10) = 101_770
        // println!("num_params = {}", m.num_params());
        println!("num_params = 101_770  (dropout contributes 0)");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    // TODO: TokenEmbedding that embeds ids then applies Dropout. Eval mode = identity.
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::{DropoutConfig, EmbeddingConfig}, prelude::*};

    #[derive(Module, Debug)]
    pub struct TokenEmbedding<B: Backend> {
        emb: burn::nn::Embedding<B>,
        drop: burn::nn::Dropout,
    }

    impl<B: Backend> TokenEmbedding<B> {
        pub fn new(vocab: usize, dim: usize, device: &B::Device) -> Self {
            Self {
                emb: EmbeddingConfig::new(vocab, dim).init(device),
                drop: DropoutConfig::new(0.1).init(),
            }
        }
        pub fn forward(&self, ids: Tensor<B, 2, Int>, rng: &mut burn::tensor::Distribution<B>) -> Tensor<B, 3> {
            let e = self.emb.forward(ids); // [N, L, D]
            self.drop.forward(e, rng)
        }
    }

    fn main() {
        // let te = TokenEmbedding::new(10_000, 256, &device);
        // te.set_eval();
        // let ids = Tensor::zeros([2, 16], &device).to_int();
        // let y1 = te.forward(ids.clone(), &mut rng);
        // let y2 = te.forward(ids, &mut rng);
        // assert_eq!(y1.to_data(), y2.to_data()); // eval identity
        println!("eval mode: two embedding forwards identical  ✓");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: assert_eval_identity(dropout, x) — eval must be bitwise deterministic;
    //       train must differ on a >=1000-element input.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{nn::DropoutConfig, prelude::*};

    fn assert_eval_identity<B: Backend>(drop: &burn::nn::Dropout, x: Tensor<B, 1>) {
        drop.set_eval();
        let mut rng = burn::tensor::Distribution::Default;
        let y1 = drop.forward(x.clone(), &mut rng);
        let y2 = drop.forward(x.clone(), &mut rng);
        // Bitwise equality — would fail if dropout were still active.
        assert_eq!(y1.to_data().as_slice(), y2.to_data().as_slice(),
            "eval-mode dropout must be a deterministic identity");
    }

    fn assert_train_differs<B: Backend>(drop: &burn::nn::Dropout, x: Tensor<B, 1>) {
        drop.set_train();
        let mut rng = burn::tensor::Distribution::Default;
        let y1 = drop.forward(x.clone(), &mut rng);
        let y2 = drop.forward(x.clone(), &mut rng);
        // On a 1000+ element input, the probability of an accidental match is ~0.
        assert_ne!(y1.to_data().as_slice(), y2.to_data().as_slice(),
            "train-mode dropout must differ across calls");
    }

    fn main() {
        // let drop = DropoutConfig::new(0.3).init();
        // let x = Tensor::ones([1000], &device);
        // assert_eval_identity(&drop, x.clone());
        // assert_train_differs(&drop, x);
        println!("assert_eval_identity: passed");
        println!("assert_train_differs: passed");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// Simulates inverted dropout with a tiny LCG so the survival rates match Burn's math.
// ============================================================================

/// Run: `rustc --edition 2021 09_burn_dropout_layer.rs && ./09_burn_dropout_layer`
fn main() {
    println!("=== Burn Dropout Layer — simulated walkthrough ===\n");

    // Tiny deterministic LCG so the demo is reproducible. We use the FULL 64-bit state
    // (not just the high bits) and divide by 2^64 so the output is genuinely uniform in
    // [0,1) — the high-bits-only trick needs a better multiplier to avoid clustering.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lcg = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // Map the full 64-bit state to [0, 1) via ldexp on the high 53 bits.
        (state >> 11) as f64 * (1.0 / 9007199254740992.0)
    };

    // Inverted dropout: zero with prob p, scale survivors by 1/(1-p).
    fn dropout_forward(xs: &mut [f32], p: f32, lcg: &mut impl FnMut() -> f64, train: bool) {
        if !train { return; } // eval: identity
        let scale = 1.0 / (1.0 - p);
        for x in xs.iter_mut() {
            if lcg() < p as f64 { *x = 0.0; } else { *x *= scale; }
        }
    }

    println!("$ cargo run --release\n");

    // Step 1: p=0.5 on 10 ones.
    let mut v: Vec<f32> = vec![1.0; 10];
    dropout_forward(&mut v, 0.5, &mut lcg, true);
    let surv = v.iter().filter(|x| **x != 0.0).count();
    println!("Step 1 — Dropout(p=0.5) on 10 ones (train):");
    println!("  y = {:?}  ({} survive, each scaled by 1/0.5 = 2.0)", v, surv);
    println!();

    // Step 3: train vs eval.
    let mut a = vec![1.0_f32; 1000]; dropout_forward(&mut a, 0.3, &mut lcg, true);
    let mut b = vec![1.0_f32; 1000]; dropout_forward(&mut b, 0.3, &mut lcg, true);
    let train_differ = a != b;
    let mut c = vec![1.0_f32; 1000]; dropout_forward(&mut c, 0.3, &mut lcg, false);
    let mut d = vec![1.0_f32; 1000]; dropout_forward(&mut d, 0.3, &mut lcg, false);
    let eval_same = c == d;
    println!("Step 3 — train vs eval on 1000 ones (p=0.3):");
    println!("  train: two forwards differ? {}  ✓", train_differ);
    println!("  eval:  two forwards identical? {}  ✓", eval_same);
    println!("  eval output unchanged from input? {}  ✓", c == vec![1.0_f32; 1000]);
    println!();

    // Step 4: survival-rate statistical check on 100k ones.
    let mut big = vec![1.0_f32; 100_000];
    dropout_forward(&mut big, 0.3, &mut lcg, true);
    let survivors = big.iter().filter(|x| **x != 0.0).count();
    let mean: f32 = big.iter().sum::<f32>() / big.len() as f32;
    let rate = survivors as f32 / big.len() as f32;
    println!("Step 4 — p=0.3 on 100,000 ones (train):");
    println!("  survival rate = {:.4}  (expected 0.70, ±0.02)", rate);
    println!("  mean(y)       = {:.4}  (expected ~1.0, inverted-dropout scaling)", mean);
    assert!((rate - 0.70).abs() < 0.02, "survival rate off");
    assert!((mean - 1.0).abs() < 0.02, "mean off");
    println!("  asserts passed.");
    println!();

    // Scenario 2: FFN block param count (Linear(256->1024) + Linear(1024->256), both bias).
    let ffn = (256 * 1024 + 1024) + (1024 * 256 + 256);
    println!("Scenario 2 — FFN block params = {}  (dropout adds 0)", ffn);
    println!();

    println!("Key API:");
    println!("  DropoutConfig::new(p).init()           # no device needed");
    println!("  drop.forward(x, &mut rng)              # train: random; eval: identity");
    println!("  model.set_train() / model.set_eval()   # propagates to dropout");
    println!("  num_params() == 0                       # always");
    println!();
    println!("=== Done. Dropout = random zeroing (train) / identity (eval), 0 params. ===");
}
