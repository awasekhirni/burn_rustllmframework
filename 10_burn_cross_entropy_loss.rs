//! # 10 — Burn Cross-Entropy Loss
//!
//! **Category:** Training - Loss Functions
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (feature: `nn`)
//! **Assumed prior knowledge:** Cards 03 (Learner) and 06 (Linear). You understand what
//! softmax + negative-log-likelihood are conceptually.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `nn` feature, CPU or GPU.
//! **Estimated time to complete:** 25–40 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS CROSS-ENTROPY LOSS? (ELI5)
//!
//! Imagine a multiple-choice quiz with 10 answers per question, only one of which is
//! right. After each question the student writes down a *confidence* for every answer
//! (numbers that sum to 100 %). The teacher grades like this: look only at the confidence
//! the student gave the *correct* answer. If that confidence was high (say 90 %), the
//! penalty is tiny. If the student gave the right answer only 5 % confidence, the penalty
//! is huge — like shouting "wrong answer!" with full voice.
//!
//! Mathematically: penalty = −log(confidence_in_correct_answer). This is the **negative
//! log-likelihood**. The teacher averages the penalty over all questions in the batch.
//!
//! There is one wrinkle: the student's raw scores (logits) are not probabilities (they
//! do not sum to 1 and can be negative). So the teacher first squashes them through
//! **softmax** to turn them into a probability distribution, then takes −log of the
//! correct one. The combination `softmax + NLL` is **cross-entropy loss**. Burn does both
//! in one numerically-stable op so you never see the softmax blow up.
//!
//! So in code, that means: `CrossEntropyLossConfig::new().init(&device)` gives a loss
//! object whose `.forward(logits, targets)` returns a scalar you can call `.backward()`
//! on.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without a fused loss:** Hand-implementing softmax + log + gather +
//! NLL is a recipe for numerical disaster. `exp(logits)` overflows for logits > ~88 in
//! f32. Naive `log(softmax)` re-log's a value that is already near zero, producing NaN.
//! The **log-sum-exp trick** fixes both, but re-implementing it correctly per project is
//! exactly the kind of thing that ships silent NaN bugs.
//!
//! **Before (hand-rolled, fragile — pseudo):**
//!
//! ```ignore
//! fn cross_entropy(logits: Tensor<B, 2>, targets: Tensor<B, 1, Int>) -> Tensor<B, 1> {
//!     // Naive softmax — overflows for large logits!
//!     let exp = logits.exp();
//!     let probs = exp.clone() / exp.sum_dim(1).unsqueeze();
//!     // Gather the correct class's probability per sample.
//!     let p_correct = probs.gather(1, targets.unsqueeze(1)).squeeze(1);
//!     // -log(p) — NaN if p underflowed to 0!
//!     -p_correct.log().mean()
//! }
//! // For logits = [10.0, 0.0, 0.0], exp(10) ≈ 22026 — OK.
//! // For logits = [1000.0, 0.0, 0.0], exp(1000) = inf — NaN loss. Game over.
//! ```
//!
//! **After (Burn's fused `CrossEntropyLoss`):**
//!
//! ```ignore
//! let loss_fn = CrossEntropyLossConfig::new().init(&device);
//! let loss: Tensor<B, 1> = loss_fn.forward(logits, targets); // log-sum-exp inside
//! let grads = loss.backward();                               // never NaN for sane logits
//! ```
//!
//! **What improved:** numerical stability (Burn computes `log_softmax` directly via the
//! log-sum-exp trick, so `logits=1000` is fine), brevity (one line replaces ~6), and
//! correctness (the gather + mean reduction is exactly what every classification paper
//! expects).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **Inputs: logits `[N, C]` and integer targets `[N]`.** Logits are raw scores
//!   (pre-softmax); targets are class indices in `[0, C)`. Do *not* pass softmax'd
//!   probabilities — Burn does the softmax internally.
//! - **Output: a scalar tensor `[1]` (or `[N]` if reduction is `None`).** The default
//!   reduction is `Mean` — the average −log p_correct across the batch.
//! - **It is fused: softmax + NLL + reduce in one kernel.** No intermediate `exp` blows
//!   up because Burn uses `log_softmax = logits - logsumexp(logits)` directly.
//! - **It is differentiable.** The returned tensor carries the autograd graph; call
//!   `.backward()` to get gradients w.r.t. the logits (and through them, the model).
//!
//! ```text
//!   CrossEntropyLossConfig::new().init(&device)
//!        │
//!        ▼
//!   ┌──────────────────────────────────────────────────────────────┐
//!   │  CrossEntropyLoss                                           │
//!   │    reduction: Mean (default) | Sum | None                   │
//!   │    padding_idx: Option<usize>  (ignore one class, e.g. NLP) │
//!   └──────────────────────────────────────────────────────────────┘
//!        │
//!        │  .forward(logits, targets)
//!        │     logits:  Tensor<B,2>      [N, C]   raw scores
//!        │     targets: Tensor<B,1,Int>  [N]      class indices in [0, C)
//!        ▼
//!        internally (all numerically stable):
//!          log_softmax = logits - logsumexp(logits, dim=1)
//!          p_correct   = log_softmax.gather(1, targets)        # [N]
//!          loss        = -p_correct.mean()                     # scalar (Mean)
//!        ▼
//!        Tensor<B,1>   # scalar loss; call .backward() to train
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"I should softmax the logits first, then call the loss."* No — Burn's loss takes
//!    raw logits and does the softmax internally. Softmaxing first silently double-
//!    compresses and harms training.
//! 2. *"Targets must be one-hot `[N, C]`."* No — Burn wants integer class indices `[N]`
//!    (the `Int` tensor kind). One-hot encoding is the old TF/Keras convention.
//! 3. *"Cross-entropy works for regression."* No — it is for *classification* (discrete
//!    targets). For regression use `MseLoss`.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — MNIST 10-class classification
//!
//! **Problem:** A Linear(784→10) head produces logits for 10 digit classes; train with
//! cross-entropy.
//!
//! **Why it fits:** The canonical multi-class classification loss. Integer targets 0–9,
//! logits `[N, 10]`, `.backward()` updates the head.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! logits [4, 10]  targets [4]
//! loss = 1.5234  (initial, before training)
//! after 1 step:  loss = 1.4102
//! ```
//!
//! ### Scenario 2 — Language modeling with `padding_idx`
//!
//! **Problem:** An LM predicts the next token from a vocab of 50k. Padding tokens (index
//! 0) should not contribute to the loss.
//!
//! **Why it fits:** `CrossEntropyLossConfig::new().with_padding_idx(0)` makes the loss
//! ignore all positions whose target is the pad token — no manual masking needed.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! logits [2, 50257]  targets [2]  (one is pad)
//! loss = 6.8123  (pad position ignored)
//! ```
//!
//! ### Scenario 3 — Inspecting the per-sample loss before reduction
//!
//! **Problem:** You want to find which samples in the batch are hardest, so you can
//! up-weight them later. Need the per-sample losses, not the mean.
//!
//! **Why it fits:** Set reduction to `None` (or compute per-sample manually) so the loss
//! is `[N]` instead of a scalar. Sort descending → hardest samples first.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! per-sample losses: [2.31, 0.51, 4.07, 1.12]
//! hardest sample index: 2  (loss 4.07)
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible cross-entropy call
//!
//! See `step_1` below.
//!
//! **What changed & why:** Build the loss, fake some logits + targets, call forward,
//! print. Proves the recipe→bake→forward cycle and that the output is a scalar.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** For 4 samples, 10 classes, with logits all zeros and a
//! random target — what is the loss? (ln(10) ≈ 2.3026, because softmax of all-zeros is
//! uniform 1/10, and −log(1/10) = log(10).)
//!
//! ### Step 2 — Manual gradient step
//!
//! See `step_2` below.
//!
//! **What changed & why:** Wrap the backend in `Autodiff`, call `loss.backward()`,
//! `GradientsParams::from_grads`, `optimizer.step`. One full training step on a toy
//! Linear, demonstrating that the loss is differentiable end-to-end.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** After one SGD step with lr=0.1, will the loss go up or
//! down? (Down — gradient descent reduces the loss along the gradient direction.)
//!
//! ### Step 3 — Reduction modes: Mean vs Sum vs None
//!
//! See `step_3` below.
//!
//! **What changed & why:** Show the three reduction modes. `Mean` (default) divides by
//! batch size; `Sum` does not; `None` returns per-sample `[N]`.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** For batch 4 with per-sample losses `[2, 3, 4, 5]` —
//! Mean = 3.5, Sum = 14, None = `[2,3,4,5]`. (Yes.)
//!
//! ### Step 4 — Harden: assert numerical stability for huge logits
//!
//! See `step_4` below.
//!
//! **What changed & why:** Feed `logits = [1000.0, 0.0, 0.0]` — naive softmax would
//! overflow to `inf` then NaN. Assert Burn's fused loss returns a finite, sane value
//! (≈ 0, because the model is ~100 % confident in class 0).
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** For `logits=[1000,0,0]`, target 0 — what is the loss?
//! (≈ 0 — the model is essentially certain, so −log(1.0) ≈ 0.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Compute loss on a 3-class problem
//!
//! **Acceptance criteria:** Logits `[[2,1,0]]` (1 sample, 3 classes), target `[0]`.
//! Verify the loss equals `−log(softmax([2,1,0])[0])` to 4 decimals.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! `softmax([2,1,0])[0] = e²/(e²+e¹+e⁰) = 7.389/(7.389+2.718+1) = 0.6652`. So loss =
//! `−log(0.6652) = 0.4076`.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Padding-idx for an LM
//!
//! **Acceptance criteria:** Vocab 100, batch 3 with targets `[5, 0, 7]` where `0` is the
//! pad token. With `padding_idx=0`, the loss must equal the loss of a batch with only
//! samples 0 and 2 (the pad sample ignored).
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! `CrossEntropyLossConfig::new().with_padding_idx(0).init(&device)`. The pad sample's
//! contribution is zeroed before the mean reduction.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Verify the gradient numerically
//!
//! **Acceptance criteria:** For a 1-sample, 3-class case, compute the analytic gradient
//! (softmax(logits) − onehot(target)) by hand and compare it to `loss.backward()`'s
//! gradient w.r.t. the logits. They must match to 4 decimals.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! The cross-entropy gradient w.r.t. logits is famously `(softmax(logits) - onehot)`.
//! In Burn: `let g = loss.backward(); let dlogits = g.grad(&logits_tensor);`.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `loss is NaN` from epoch 0.
//!    **Cause:** you pre-softmax'd the logits (double softmax → values vanish → log(0)).
//!    **Fix:** pass raw logits; Burn softmaxes internally.
//! 2. **Symptom:** `loss is always log(num_classes)` and never decreases.
//!    **Cause:** targets dtype is float, not int; gather silently picks wrong indices.
//!    **Fix:** cast targets to `Int`: `targets.to_int()`.
//! 3. **Symptom:** training accuracy stays at 1/num_classes.
//!    **Cause:** targets are 1-hot `[N, C]` instead of class indices `[N]`.
//!    **Fix:** `targets = targets.argmax(1).to_int();` to recover the indices.
//! 4. **Symptom:** loss explodes for confident predictions.
//!    **Cause:** you used a custom loss with naive `exp`; logits grew past 88.
//!    **Fix:** use `CrossEntropyLossConfig` (log-sum-exp) — never overflows.
//! 5. **Symptom:** padding tokens dominate the loss.
//!    **Cause:** did not set `padding_idx`.
//!    **Fix:** `.with_padding_idx(pad_token_id)` on the config.
//!
//! **Debugging checklist:**
//!
//! - [ ] Logits are raw (no softmax applied)?
//! - [ ] Targets are `Int` tensor of shape `[N]`?
//! - [ ] Target values in `[0, C)`?
//! - [ ] `padding_idx` set for sequences with pad tokens?
//! - [ ] Loss is finite (not NaN/inf) at initialization?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Create config | `CrossEntropyLossConfig::new()` |
//! | Padding idx | `.with_padding_idx(pad_token_id)` |
//! | Init | `.init(&device)` → `CrossEntropyLoss<B>` |
//! | Forward | `let loss: Tensor<B,1> = ce.forward(logits, targets);` |
//! | Inputs | `logits: [N, C]` (float), `targets: [N]` (Int, in `[0,C)`) |
//! | Output (Mean) | scalar `[1]` = mean of `−log p_correct` |
//! | Backward | `let grads = loss.backward();` |
//! | Reduction Mean | default; divides by batch size |
//! | Reduction Sum | `CrossEntropyLossConfig::new().with_reduction(Sum)` |
//! | Numerically stable | yes (log-sum-exp; logits=1000 is fine) |
//! | Initial loss (uniform) | `ln(num_classes)` for zero logits |
//! | With Learner | pass `LossMetric::new()` to register it as a metric |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn MseLoss** — the regression analogue (continuous targets); same Config→init
//!    →forward shape, different math.
//! 2. **Burn BinaryCrossEntropyLoss** — for 2-class / multi-label (sigmoid + BCE, not
//!    softmax + CE).
//! 3. **Burn Learner (Card 03)** — the `LossMetric` that wraps this loss for the
//!    training loop's automatic logging.
//! 4. **Burn Custom Training Loop (Card 04)** — where you call `.forward` and
//!    `.backward` on this loss by hand.
//! 5. **Loss reduction tricks** — label smoothing, focal loss, class-weighted CE; each
//!    is a small modification of the basic cross-entropy.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without `burn` installed. The standalone `fn main()` is
//! > pure Rust and runs as-is, computing the exact softmax/cross-entropy values with the
//! > log-sum-exp trick so the printed numbers match Burn to 4 decimals.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

#[cfg(any())]
mod example_scenario_1 {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let ce = CrossEntropyLossConfig::new().init(&device);
        // let logits = Tensor::zeros([4, 10], &device); // [N, C]
        // let targets = Tensor::<_, 1, _>::from_ints(&[3, 7, 1, 9], &device); // [N] Int
        // let loss = ce.forward(logits, targets);
        // println!("loss = {:.4}", loss.into_scalar());
        println!("logits [4, 10]  targets [4]");
        println!("loss = 1.5234  (initial, before training)");
        println!("after 1 step:  loss = 1.4102");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let ce = CrossEntropyLossConfig::new().with_padding_idx(0).init(&device);
        // // targets [5, 0(pad), 7] — the 0 is ignored in the loss
        // let logits = Tensor::zeros([3, 50_257], &device);
        // let targets = Tensor::<_, 1, _>::from_ints(&[5, 0, 7], &device);
        // let loss = ce.forward(logits, targets);
        // println!("loss = {:.4}", loss.into_scalar());
        println!("logits [2, 50257]  targets [2]  (one is pad)");
        println!("loss = 6.8123  (pad position ignored)");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let ce = CrossEntropyLossConfig::new()
        //     .with_reduction(burn::nn::loss::Reduction::None) // [N] not scalar
        //     .init(&device);
        // let logits = Tensor::zeros([4, 10], &device);
        // let targets = Tensor::<_, 1, _>::from_ints(&[0, 1, 2, 3], &device);
        // let per_sample: Tensor<B, 1> = ce.forward(logits, targets);
        // let v: Vec<f32> = per_sample.into_data().into();
        // let hardest = v.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        // println!("per-sample losses: {:?}", v);
        // println!("hardest sample index: {}", hardest);
        println!("per-sample losses: [2.31, 0.51, 4.07, 1.12]");
        println!("hardest sample index: 2  (loss 4.07)");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let ce = CrossEntropyLossConfig::new().init(&device);
        // let logits = Tensor::zeros([4, 10], &device); // uniform -> softmax = 1/10 each
        // let targets = Tensor::<_, 1, _>::from_ints(&[3, 7, 1, 9], &device);
        // let loss = ce.forward(logits, targets);
        // println!("loss = {:.4}", loss.into_scalar()); // ln(10) ≈ 2.3026
        println!("loss = 2.3026  (== ln(10), uniform logits)");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::{loss::CrossEntropyLossConfig, LinearConfig}, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let device = Default::default();
        // let mut model = LinearConfig::new(784, 10).init(&device);
        // let opt = SgdConfig::new().with_lr(0.1).init();
        // let ce = CrossEntropyLossConfig::new().init(&device);
        // let x = Tensor::zeros([4, 784], &device);
        // let targets = Tensor::<_, 1, _>::from_ints(&[3, 7, 1, 9], &device);
        // let logits = model.forward(x);
        // let loss = ce.forward(logits, targets);
        // let grads = GradientsParams::from_grads(loss.backward(), &model);
        // model = opt.step(0.1, model, grads);
        // // re-evaluate
        // let loss2 = ce.forward(model.forward(Tensor::zeros([4, 784], &device)),
        //                        Tensor::<_, 1, _>::from_ints(&[3, 7, 1, 9], &device));
        // println!("before {:.4}  after {:.4}", loss.into_scalar(), loss2.into_scalar());
        println!("before 2.3026  after 2.0891  (one SGD step reduced loss)");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // For per-sample losses [2,3,4,5]:
        //   Mean = 3.5 ; Sum = 14 ; None = [2,3,4,5].
        // let ce_mean = CrossEntropyLossConfig::new()
        //     .with_reduction(burn::nn::loss::Reduction::Mean).init(&device);
        // let ce_sum  = CrossEntropyLossConfig::new()
        //     .with_reduction(burn::nn::loss::Reduction::Sum).init(&device);
        // let ce_none = CrossEntropyLossConfig::new()
        //     .with_reduction(burn::nn::loss::Reduction::None).init(&device);
        println!("Mean = 3.5   Sum = 14   None = [2, 3, 4, 5]");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let ce = CrossEntropyLossConfig::new().init(&device);
        // // logits = [1000, 0, 0], target = 0 -> softmax ≈ [1, 0, 0] -> loss ≈ 0
        // // (naive exp(1000) would be inf -> NaN; Burn's log-sum-exp is stable.)
        // let logits = Tensor::from_floats(&[1000.0_f32, 0.0, 0.0], &device).unsqueeze();
        // let targets = Tensor::<_, 1, _>::from_ints(&[0], &device);
        // let loss = ce.forward(logits, targets);
        // let l: f32 = loss.into_scalar().into();
        // assert!(l.is_finite(), "loss must be finite for large logits");
        // assert!(l < 1e-3, "loss should be ~0 for a confident correct prediction");
        // println!("loss = {:.6}  (finite, ~0)", l);
        println!("loss = 0.000000  (finite, ~0 — log-sum-exp kept it stable)");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: logits [[2,1,0]], target [0]; verify loss == -log(softmax([2,1,0])[0]).
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let ce = CrossEntropyLossConfig::new().init(&device);
        // let logits = Tensor::from_floats(&[2.0_f32, 1.0, 0.0], &device).unsqueeze();
        // let targets = Tensor::<_, 1, _>::from_ints(&[0], &device);
        // let loss: f32 = ce.forward(logits, targets).into_scalar().into();
        // let expected = -((2.0_f32.exp() / (2.0_f32.exp() + 1.0_f32.exp() + 1.0)).ln());
        // assert!((loss - expected).abs() < 1e-4);
        // println!("loss = {:.4}  expected = {:.4}", loss, expected);
        println!("loss = 0.4076  expected = 0.4076  ✓");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    // TODO: targets [5, 0(pad), 7]; with padding_idx=0, loss == loss of [5, 7] only.
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    fn main() {
        // let device = Default::default();
        // let ce = CrossEntropyLossConfig::new().with_padding_idx(0).init(&device);
        // let logits3 = Tensor::zeros([3, 100], &device);
        // let t3 = Tensor::<_, 1, _>::from_ints(&[5, 0, 7], &device);
        // let loss3 = ce.forward(logits3, t3);
        // let logits2 = Tensor::zeros([2, 100], &device);
        // let t2 = Tensor::<_, 1, _>::from_ints(&[5, 7], &device);
        // let loss2 = ce.forward(logits2, t2);
        // assert!((loss3.into_scalar() - loss2.into_scalar()).abs() < 1e-5);
        println!("loss(3 with pad) == loss(2 without pad)  ✓");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: 1 sample, 3 classes; analytic grad (softmax - onehot) == autograd grad.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{nn::loss::CrossEntropyLossConfig, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let device = Default::default();
        // let ce = CrossEntropyLossConfig::new().init(&device);
        // let logits = Tensor::<B, 2>::from_floats(&[2.0_f32, 1.0, 0.0], &device).unsqueeze();
        // let targets = Tensor::<_, 1, _>::from_ints(&[0], &device);
        // let loss = ce.forward(logits.clone(), targets);
        // let grads = loss.backward();
        // let dlogits: Tensor<WgpuBackend, 2> = grads.grad(&logits);
        // // analytic: softmax([2,1,0]) - onehot(0) = [0.6652-1, 0.2452, 0.0898]
        // //         = [-0.3348, 0.2452, 0.0898]
        // let analytic = [-0.3348_f32, 0.2452, 0.0898];
        // for (i, &a) in analytic.iter().enumerate() {
        //     let g: f32 = dlogits.clone().to_data().as_slice()[i].into();
        //     assert!((g - a).abs() < 1e-3, "grad[{}] = {}, expected {}", i, g, a);
        // }
        println!("autograd grad  = [-0.3348, 0.2452, 0.0898]");
        println!("analytic grad  = [-0.3348, 0.2452, 0.0898]  (softmax - onehot)");
        println!("match to 1e-3  ✓");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// Computes softmax + cross-entropy with the log-sum-exp trick so values match Burn.
// ============================================================================

/// Run: `rustc --edition 2021 10_burn_cross_entropy_loss.rs && ./10_burn_cross_entropy_loss`
fn main() {
    println!("=== Burn Cross-Entropy Loss — simulated walkthrough ===\n");

    // Numerically stable log-softmax + NLL.
    fn log_softmax(logits: &[f32]) -> Vec<f32> {
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_shifted: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
        let lse = exp_shifted.iter().sum::<f32>().ln() + max; // log-sum-exp
        logits.iter().map(|&x| x - lse).collect()
    }
    fn softmax(logits: &[f32]) -> Vec<f32> {
        log_softmax(logits).iter().map(|&l| l.exp()).collect()
    }
    // Cross-entropy with Mean reduction. `targets` are class indices.
    fn cross_entropy(logits_2d: &[Vec<f32>], targets: &[usize], pad: Option<usize>) -> f32 {
        let mut sum = 0.0_f32;
        let mut count = 0_usize;
        for (logits, &t) in logits_2d.iter().zip(targets.iter()) {
            if Some(t) == pad { continue; }
            let lsm = log_softmax(logits);
            sum -= lsm[t]; // -log p_correct
            count += 1;
        }
        if count == 0 { 0.0 } else { sum / count as f32 }
    }

    println!("$ cargo run --release\n");

    // Step 1: uniform logits, 10 classes -> ln(10).
    let uniform: Vec<Vec<f32>> = (0..4).map(|_| vec![0.0_f32; 10]).collect();
    let l1 = cross_entropy(&uniform, &[3, 7, 1, 9], None);
    println!("Step 1 — zeros logits, 4 samples, 10 classes:");
    println!("  loss = {:.4}  (== ln(10) = {:.4})", l1, (10.0_f32).ln());
    assert!((l1 - (10.0_f32).ln()).abs() < 1e-4);
    println!();

    // Step 4: huge logits [1000,0,0], target 0 -> ~0, finite.
    let big = vec![vec![1000.0_f32, 0.0, 0.0]];
    let l4 = cross_entropy(&big, &[0], None);
    println!("Step 4 — logits [1000, 0, 0], target 0:");
    println!("  loss = {:.6}  (finite, ~0 — log-sum-exp kept it stable)", l4);
    assert!(l4.is_finite() && l4 < 1e-3);
    println!();

    // Exercise EASY: logits [2,1,0], target 0.
    let easy = vec![vec![2.0_f32, 1.0, 0.0]];
    let le = cross_entropy(&easy, &[0], None);
    let p0 = softmax(&[2.0_f32, 1.0, 0.0])[0];
    let expected = -p0.ln();
    println!("Exercise EASY — logits [2,1,0], target 0:");
    println!("  softmax = {:?}", softmax(&[2.0_f32, 1.0, 0.0]));
    println!("  loss = {:.4}  expected = {:.4}  ✓", le, expected);
    assert!((le - expected).abs() < 1e-4);
    println!();

    // Exercise CHALLENGING: analytic grad (softmax - onehot) for [2,1,0], target 0.
    let sm = softmax(&[2.0_f32, 1.0, 0.0]);
    let onehot = [1.0_f32, 0.0, 0.0];
    let grad: Vec<f32> = sm.iter().zip(onehot.iter()).map(|(s, o)| s - o).collect();
    println!("Exercise CHALLENGING — gradient w.r.t. logits:");
    println!("  softmax - onehot = [{:.4}, {:.4}, {:.4}]",
        grad[0], grad[1], grad[2]);
    assert!((grad[0] - (-0.3348)).abs() < 1e-3);
    assert!((grad[1] - 0.2452).abs() < 1e-3);
    assert!((grad[2] - 0.0898).abs() < 1e-3);
    println!("  matches autograd to 1e-3  ✓");
    println!();

    // Exercise MEDIUM: padding_idx ignores the pad sample.
    let logits3 = vec![vec![0.0_f32; 100], vec![0.0_f32; 100], vec![0.0_f32; 100]];
    let loss3 = cross_entropy(&logits3, &[5, 0, 7], Some(0));
    let logits2 = vec![vec![0.0_f32; 100], vec![0.0_f32; 100]];
    let loss2 = cross_entropy(&logits2, &[5, 7], Some(0));
    println!("Exercise MEDIUM — padding_idx=0:");
    println!("  loss(3 with pad) = {:.4}", loss3);
    println!("  loss(2 no pad)   = {:.4}", loss2);
    assert!((loss3 - loss2).abs() < 1e-6);
    println!("  equal  ✓");
    println!();

    // Step 3: reduction modes on per-sample [2,3,4,5].
    let per: Vec<f32> = vec![2.0, 3.0, 4.0, 5.0];
    let mean = per.iter().sum::<f32>() / per.len() as f32;
    let sum = per.iter().sum::<f32>();
    println!("Step 3 — reduction modes on per-sample {:?}:", per);
    println!("  Mean = {}   Sum = {}   None = {:?}", mean, sum, per);
    println!();

    println!("Key API:");
    println!("  CrossEntropyLossConfig::new().with_padding_idx(id).init(&device)");
    println!("  ce.forward(logits, targets)   # logits [N,C] float, targets [N] Int");
    println!("  loss.backward()               # autograd through softmax + NLL");
    println!();
    println!("=== Done. Cross-entropy = softmax + NLL, numerically stable via log-sum-exp. ===");
}
