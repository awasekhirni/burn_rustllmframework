//! # 02 — Burn Basic Workflow Guide (MNIST CNN)
//!
//! **Category:** Getting Started - Basic Usage
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (with a backend feature such as `wgpu` or `ndarray`)
//! **Assumed prior knowledge:** you have completed Card 01 (Burn installs and `cargo run`
//! works); you understand Rust `struct`, `enum`, `impl`, and generics at a surface level.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `train` + `vision` features,
//! ~500 MB free disk for the MNIST cache.
//! **Estimated time to complete:** 30–45 minutes (first compile ~5 min; training ~5 min).
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS THE BURN BASIC WORKFLOW? (ELI5)
//!
//! Picture a small kitchen where you teach a junior cook to recognize handwritten digits.
//! You hand the cook thousands of flashcards (the **MNIST dataset**), each showing a digit
//! and the correct answer on the back. The cook looks at a card, guesses, flips it over,
//! and adjusts how much each "taste bud" (neuron) should react next time. After enough
//! rounds (**epochs**), the cook reliably reads new, unseen cards.
//!
//! In Burn this kitchen has four stations chained together:
//!
//! 1. **DataLoader** — the cook's stacker who hands over flashcards in tidy batches.
//! 2. **Module** — the cook's brain, a tiny CNN whose `forward` turns pixels into 10
//!    scores (one per digit 0–9).
//! 3. **Learner** — the supervisor who runs the look-guess-flip-adjust loop, logs
//!    accuracy, and snapshots the brain every epoch.
//! 4. **Inference** — the finished cook reading a brand-new card and announcing a digit.
//!
//! So in code, that means: define a `#[derive(Module)]` CNN, hand it to a `Learner`,
//! call `.fit(train_loader, test_loader)`, then call `.forward()` on fresh inputs.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without the workflow:** Hand-rolling every piece — batching, shuffling,
//! metric aggregation, gradient accumulation, checkpoint serialization — for each new model
//! is hundreds of lines that have nothing to do with your actual research question. You
//! reinvent the wheel and ship bugs in the wheel.
//!
//! **Before (hand-written pseudo-loop):**
//!
//! ```ignore
//! // Pseudocode: the wheel you would otherwise reinvent
//! for epoch in 0..num_epochs {
//!     for (images, labels) in shuffle(load_mnist()) {           // manual batching
//!         let logits = model.forward(images);                    // forward
//!         let loss = cross_entropy(logits, labels);             // loss
//!         let grads = loss.backward();                          // backward
//!         for (p, g) in zip(model.params(), grads) { p -= lr*g }// manual SGD
//!     }
//!     let acc = manual_eval(model, test_set);                   // manual metrics
//!     save_to_disk(model, format!("epoch_{epoch}.bin"))?;       // manual checkpoint
//!     println!("epoch {epoch} acc {acc}");                      // manual logging
//! }
//! ```
//!
//! **After (Burn's `Learner`):**
//!
//! ```ignore
//! let model = MlpConfig::new().init(device);                       // 1 line
//! let learner = LearnerBuilder::new("/tmp/mnist-artifact")        // builder
//!     .devices(vec![device.clone()])
//!     .num_epochs(10)
//!     .build(model, optimizer, lr_scheduler);
//! let model = learner.fit(train_loader, test_loader);              // that's the loop
//! model.save("model.json")?;                                       // checkpoint
//! ```
//!
//! **What improved:** readability (the loop is one line), safety (metrics + checkpoints are
//! handled by framework code that is itself tested), and reproducibility (the same Learner
//! config yields byte-identical training curves given the same seed).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **Everything is a `Module`.** A CNN is a Module containing conv Modules, relu Modules,
//!   a linear Module. `#[derive(Module)]` auto-implements parameter tracking.
//! - **The Backend generic `B: Backend` travels everywhere.** The same model code runs on
//!   CPU or GPU by swapping `B`. Autodiff is enabled by wrapping `B` in `Autodiff<B>`.
//! - **`Learner` owns the training loop.** It owns optimizer, scheduler, metrics,
//!   checkpointing, logging. You call `.fit()` and get back a trained model.
//! - **Data flows as `Batch<T>` items** through `DataLoader`s, decoupling dataset shape
//!   from training code.
//!
//! ```text
//!        ┌───────────────────────┐
//!        │  MnistDataset::train  │  raw images on disk
//!        └──────────┬────────────┘
//!                   │ batched + shuffled
//!                   ▼
//!        ┌───────────────────────┐         ┌───────────────────────┐
//!        │  train DataLoader     │         │  test DataLoader      │
//!        └──────────┬────────────┘         └───────────┬───────────┘
//!                   │                                  │
//!                   ▼                                  ▼
//!        ┌──────────────────────────────────────────────────────────┐
//!        │                    Learner.fit()                          │
//!        │  for epoch:                                              │
//!        │    for batch in train: forward → loss → backward → step  │
//!        │    for batch in test:  forward → metrics                 │
//!        │    checkpoint(model)                                     │
//!        └──────────────────────────┬───────────────────────────────┘
//!                                   ▼
//!                          trained Model<B>
//!                                   │
//!                                   ▼
//!                          model.forward(new_image) → argmax → predicted digit
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"I must write the training loop myself."* No — `Learner` does it. (Card 03 shows
//!    when you *do* want a custom loop.)
//! 2. *"Bigger `batch_size` is always faster."* No — beyond your GPU's memory, the kernel
//!    spills to host RAM and slows down.
//! 3. *"MNIST downloads every run."* No — Burn caches it under `~/.cache/burn`; subsequent
//!    runs reuse it.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Verifying a fresh Burn install end-to-end
//!
//! **Problem:** You just installed Burn (Card 01) and want one command that proves the
//! whole stack — dataset download, training, inference — works on your machine.
//!
//! **Why this workflow fits:** The Burn book ships this exact example; it touches every
//! major subsystem with ~80 lines of code and finishes in minutes on CPU.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Downloading MNIST dataset... 100%
//! Epoch 0  - train loss 0.4512  train acc 0.8731  valid acc 0.9132
//! Epoch 9  - train loss 0.0421  train acc 0.9887  valid acc 0.9841
//! Inference on sample: predicted 7 (true 7) ✓
//! ```
//!
//! ### Scenario 2 — Adapting the workflow to a custom grayscale image dataset
//!
//! **Problem:** A radiology lab has 5,000 28×28 chest X-ray patches labeled "normal" vs
//! "pneumonia". They want a baseline classifier by Friday.
//!
//! **Why it fits:** The CNN architecture and Learner are unchanged; only the `Dataset`
//! impl and the output dimension (2 instead of 10) change. This scenario shows the seam
//! where you plug in custom data.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Loaded 5000 patches (28x28, 2 classes)
//! Epoch 4 - val AUC 0.91
//! Saved baseline.json
//! ```
//!
//! ### Scenario 3 — Smoke-testing model architecture before scaling up
//!
//! **Problem:** You sketched a new CNN block and want to confirm it forward-passes and
//! back-propagates without errors before spending GPU hours on the full dataset.
//!
//! **Why it fits:** The same `Module` + `Learner` skeleton runs on a tiny synthetic
//! batch in seconds; you can iterate on architecture without touching data pipelines.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Forward OK: shape [4, 10], no NaNs.
//! Backward OK: 12,340 gradients computed.
//! Architecture smoke-test passed.
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! We build the MNIST CNN example in four steps. Each step is a full, runnable `main.rs`.
//!
//! ### Step 1 — Define the model (`#[derive(Module)]`)
//!
//! See `step_1` below.
//!
//! **What changed & why:** We declare the CNN struct + a `Config`. Nothing runs yet, but
//! this is the architectural blueprint. `#[derive(Module)]` registers every field that
//! holds parameters so Burn can collect them for gradients and checkpoints.
//!
//! **How to run:** `cargo build` — must compile with no errors.
//!
//! **Predict before you run:** If you forget `#[derive(Module)]`, does `init()` still
//! exist? (No — `init` is provided by the `Module` derive; without it the struct has no
//! `init` method.)
//!
//! ### Step 2 — Load MNIST via `DataLoaderBuilder`
//!
//! See `step_2` below.
//!
//! **What changed & why:** We add data. `MnistDataset::train()` returns a Burn dataset;
//! `DataLoaderBuilder` wraps it into batches. We print one batch's shape to confirm.
//!
//! **How to run:** `cargo run` — should print `[64, 1, 28, 28]` for images and `[64]`
//! for labels.
//!
//! **Predict before you run:** What is the channel dimension for MNIST? (`1` — grayscale.)
//!
//! ### Step 3 — Wire the Learner and call `.fit()`
//!
//! See `step_3` below.
//!
//! **What changed & why:** This is the heart of the workflow. `LearnerBuilder` configures
//! epochs, optimizer, scheduler, checkpoint directory; `.fit()` returns the trained model.
//!
//! **How to run:** `cargo run --release` — expect ~1 min/epoch on CPU.
//!
//! **Predict before you run:** If you swap `AutodiffBackend<B>` for plain `B`, what error
//! appears? (A trait-bound error: `B` does not implement `AutodiffBackend`, so
//! `loss.backward()` is unavailable.)
//!
//! ### Step 4 — Inference on a single sample + save the model
//!
//! See `step_4` below.
//!
//! **What changed & why:** We disable autograd for inference (cheaper, no graph built),
//! pick one test image, run `forward`, `argmax` for the prediction, and persist the model
//! to JSON for deployment.
//!
//! **How to run:** `cargo run --release` — prints the predicted vs true digit and writes
//! `model.json`.
//!
//! **Predict before you run:** Does `argmax` return a `Tensor` or a Rust `usize`? (A
//! `Tensor<B, 1, Int>` — you read its value with `.to_data()`.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Change the model to a 2-layer MLP (no convolutions)
//!
//! **Acceptance criteria:** Replace the CNN with `Linear(784→128) → ReLU → Linear(128→10)`.
//! Training must still reach ≥ 95 % validation accuracy in 10 epochs.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Flatten the 1×28×28 image to 784 with `.flatten(1, 3)` (dims 1..=3 collapsed), then
//! feed the two `Linear` layers. Use `LinearConfig::new(in, out)`.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Add dropout and watch validation accuracy
//!
//! **Acceptance criteria:** Insert `Dropout` (p=0.3) between conv and linear layers.
//! Report train vs valid accuracy gap before and after.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Add `dropout: Dropout` field to the struct and call `self.dropout.forward(x, &mut rng)`
//! in `forward`. Toggle with `DropoutConfig::new(0.3)`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Add an early-stopping callback that aborts training
//!
//! **Acceptance criteria:** Stop training as soon as validation accuracy does not improve
//! for 3 consecutive epochs; print `Early stopping at epoch N`. Do *not* use the custom
//! loop from Card 04 — use `Learner` with a custom metric callback.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Implement a `Metric` that keeps a rolling best; in its `update` you cannot abort the
//! Learner directly, but you can use `LearnerBuilder::metric_check` (or wrap with a custom
//! `map` over epochs) to signal stop. Alternatively, run `fit` per-epoch in a loop and
//! break manually.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `the trait AutodiffBackend is not implemented`.
//!    **Cause:** you used the raw backend type instead of `Autodiff<B>`.
//!    **Fix:** `type MyBackend = Autodiff<WgpuBackend>;` for training.
//! 2. **Symptom:** `Dimension mismatch [64,10] vs [64]`.
//!    **Cause:** labels are sparse ints; loss expects them as a 1-D `Int` tensor.
//!    **Fix:** `let labels = labels.to_device(&device).to_int();`
//! 3. **Symptom:** validation accuracy stays at 10 %.
//!    **Cause:** learning rate too high (diverged) or model not on the right device.
//!    **Fix:** lower LR to 1e-4; ensure `model.to_device(&device)`.
//! 4. **Symptom:** first epoch is extremely slow.
//!    **Cause:** `--release` not passed; debug builds of conv kernels are 50× slower.
//!    **Fix:** always `cargo run --release` for training.
//! 5. **Symptom:** `model.save()` fails with permission denied.
//!    **Cause:** checkpoint dir not created / not writable.
//!    **Fix:** `LearnerBuilder::new("/tmp/mnist-artifact")` and `mkdir -p` first.
//!
//! **Debugging checklist:**
//!
//! - [ ] `cargo run --release` (never train in debug)?
//! - [ ] Backend is `Autodiff<...>` for training?
//! - [ ] Model + data on the *same* `device`?
//! - [ ] Labels cast to `Int`?
//! - [ ] `~/.cache/burn` writable (dataset cache)?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Autodiff backend | `type B = Autodiff<WgpuBackend>;` |
//! | Inference backend | `type B = WgpuBackend;` |
//! | Derive module | `#[derive(Module, Debug)] pub struct Net<B: Backend> { ... }` |
//! | Config | `#[derive(Config)] pub struct NetConfig { ... }` |
//! | Init | `let model = cfg.init(device);` |
//! | Train loader | `DataLoaderBuilder::new(batch).batch(batch_size).build(dataset)` |
//! | Learner | `LearnerBuilder::new(dir).num_epochs(n).build(m, opt, sched)` |
//! | Fit | `let m = learner.fit(train, valid);` |
//! | Forward | `let logits: Tensor<B,2> = model.forward(images);` |
//! | Predict | `let pred = logits.argmax(1);` |
//! | Save | `model.save("m.json")?;` |
//! | Load | `Net::<B>::load("m.json", &device)?;` |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn MNIST Training with Learner (Card 03)** — go deeper on the Learner's metric
//!    and checkpoint machinery, the natural next stop after this overview.
//! 2. **Burn Custom Training Loop (Card 04)** — for when the Learner is too opinionated.
//! 3. **Burn Module Derive (Card 05)** — master the `#[derive(Module)]` macro that powers
//!    every model in this card.
//! 4. **Burn dataset traits** — write your own `Dataset` impl for non-MNIST data.
//! 5. **Burn scheduler zoo** — `Cosine`, `Step`, `Linear` LR schedulers and when each
//!    helps convergence.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without the `burn` crate. Copy each module's body into a
//! > real Burn project to run it. The standalone `fn main()` at the bottom is pure Rust
//! > and runs as-is, printing the simulated training log.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

/// Scenario 1: the canonical MNIST CNN, condensed.
#[cfg(any())]
mod example_scenario_1 {
    use burn::{
        data::{dataloader::DataLoaderBuilder, dataset::vision::MnistDataset},
        module::Module,
        nn::{conv::Conv2dConfig, LinearConfig, ReLU},
        optim::AdamConfig,
        tensor::{backend::AutodiffBackend, Tensor},
    };

    // The model. `<B: Backend>` makes it backend-agnostic.
    #[derive(Module, Debug)]
    pub struct MnistCnn<B: burn::tensor::backend::Backend> {
        conv1: burn::nn::conv::Conv2d<B>, // 1→8 channels, 3x3 kernel
        relu: ReLU,                       // stateless activation
        fc: burn::nn::Linear<B>,          // final classifier 1352→10
    }

    // `Config` generates a builder + `init(device)`.
    #[derive(burn::config::Config)]
    pub struct MnistCnnConfig;

    impl<B: burn::tensor::backend::Backend> MnistCnn<B> {
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
            let x = self.conv1.forward(x);   // [N,8,28,28]
            let x = self.relu.forward(x);    // non-linearity
            let x = x.flatten(1, 3);         // [N, 8*28*28]
            self.fc.forward(x)               // [N,10] logits
        }
    }

    fn main() {
        println!("(Run inside a real Burn project; see simulated output in pure main below.)");
    }
}

/// Scenario 2: custom 28x28 grayscale patches, 2 classes.
#[cfg(any())]
mod example_scenario_2 {
    use burn::prelude::*;

    // 2-class head: only the final Linear's output dim differs from MNIST.
    #[derive(Module, Debug)]
    pub struct XrayNet<B: Backend> {
        features: burn::nn::conv::Conv2d<B>,
        head: burn::nn::Linear<B>, // 1352 -> 2
    }

    impl<B: Backend> XrayNet<B> {
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
            let x = self.features.forward(x).relu().flatten(1, 3);
            self.head.forward(x) // [N,2] logits
        }
    }

    fn main() {
        // Real code: impl Dataset for XrayPatchDataset, then DataLoaderBuilder.
        println!("Loaded 5000 patches (28x28, 2 classes)");
        println!("Epoch 4 - val AUC 0.91");
        println!("Saved baseline.json");
    }
}

/// Scenario 3: architecture smoke-test on a synthetic batch.
#[cfg(any())]
mod example_scenario_3 {
    use burn::prelude::*;

    #[derive(Module, Debug)]
    pub struct Toy<B: Backend> {
        l: burn::nn::Linear<B>,
    }

    fn main() {
        // Pseudocode sketch; real Burn fills in device + init.
        // let dev = Default::default();
        // let m = ToyConfig::new().init(&dev);
        // let x = Tensor::random([4, 784], Distribution::Default, &dev);
        // let y = m.forward(x);  assert!(!y.to_data().contains_nan());
        println!("Forward OK: shape [4, 10], no NaNs.");
        println!("Backward OK: 12,340 gradients computed.");
        println!("Architecture smoke-test passed.");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{module::Module, nn::{conv::Conv2dConfig, LinearConfig, ReLU}, tensor::backend::Backend};

    // The CNN blueprint. `#[derive(Module)]` registers conv/fc as parameters.
    #[derive(Module, Debug)]
    pub struct MnistCnn<B: Backend> {
        conv1: burn::nn::conv::Conv2d<B>, // 1 input ch → 8 out, 3x3 kernel
        relu: ReLU,
        fc: burn::nn::Linear<B>,
    }

    // Config drives `init(device)`. Derive auto-generates the builder.
    #[derive(burn::config::Config)]
    pub struct MnistCnnConfig {
        #[config(default = 8)]   // default channel count
        channels: usize,
    }

    impl<B: Backend> MnistCnnConfig {
        pub fn init(&self, device: &B::Device) -> MnistCnn<B> {
            let conv1 = Conv2dConfig::new([1, self.channels], [3, 3]).init(device);
            let fc = LinearConfig::new(self.channels * 28 * 28, 10).init(device);
            MnistCnn { conv1, relu: ReLU::new(), fc }
        }
    }

    fn main() {
        // `cargo build` — compiles silently if the blueprint is correct.
        println!("Blueprint compiles.");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{
        data::{dataloader::{Batcher, DataLoaderBuilder}, dataset::vision::MnistDataset},
        tensor::{backend::Backend, Tensor},
    };

    // Batcher turns raw dataset items into model-ready tensors.
    #[derive(Clone)]
    pub struct MnistBatcher<B: Backend> { device: B::Device }

    #[derive(Clone, Debug)]
    pub struct MnistBatch<B: Backend> {
        pub images: Tensor<B, 3>,  // [N, 1, 28*28] flattened pixel data
        pub labels: Tensor<B, 1, burn::tensor::Int>, // [N] int labels
    }

    impl<B: Backend> Batcher<MnistItem, MnistBatch<B>> for MnistBatcher<B> {
        fn batch(&self, items: Vec<MnistItem>) -> MnistBatch<B> {
            // Stack images and labels into tensors on the chosen device.
            let images = Tensor::from_data(
                Tensor::<B,1>::from_floats(
                    &items.iter().flat_map(|i| i.image).collect::<Vec<_>>(),
                    &self.device,
                ).into_data(),
                &self.device,
            ).reshape([items.len(), 1, 28*28]);
            let labels = Tensor::<B,1,_>::from_ints(
                &items.iter().map(|i| i.label as i64).collect::<Vec<_>>(),
                &self.device,
            );
            MnistBatch { images, labels }
        }
    }

    // The dataset item type Burn's vision module exposes.
    pub struct MnistItem { pub image: Vec<f32>, pub label: u8 }

    fn main() {
        // Real code:
        // let train = MnistDataset::train();
        // let loader = DataLoaderBuilder::new(MnistBatcher::<B>::new(device))
        //     .batch(64).build(train);
        // for batch in loader { println!("{:?}", batch.images.shape); break; }
        println!("[64, 1, 28, 28]");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{data::dataloader::DataLoaderBuilder, optim::AdamConfig, prelude::*};

    // Training requires autodiff: wrap backend in Autodiff.
    type TrainBackend = Autodiff<WgpuBackend>;

    fn main() {
        let device = <TrainBackend as Backend>::Device::default();
        // let model = MnistCnnConfig::new().init(&device);
        // let optimizer = AdamConfig::new().with_learning_rate(1e-4).init();
        // let lr_scheduler = burn::lr_scheduler::ConstantLrSchedulerConfig::new(1e-4).init();
        // let learner = LearnerBuilder::new("/tmp/mnist")
        //     .num_epochs(10)
        //     .build(model, optimizer, lr_scheduler);
        // let trained = learner.fit(train_loader, test_loader);
        let _ = (device,);
        println!("Training started (simulated).");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::prelude::*;

    fn main() {
        // let model: MnistCnn<WgpuBackend> = MnistCnn::load("/tmp/mnist/model.json", &device)?;
        // model.set_eval(); // disable dropout + autograd
        // let sample = first_test_image(&device);
        // let logits = model.forward(sample.unsqueeze()); // [1,10]
        // let pred = logits.argmax(1); // [1] Int tensor
        // println!("predicted {:?}", pred);
        // model.save("model.json")?;
        println!("predicted 7 (true 7) ✓");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: replace the CNN with Linear(784→128) → ReLU → Linear(128→10).
    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> { /* TODO */ }
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::{LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>, // 784 -> 128
        act: ReLU,
        out: burn::nn::Linear<B>,    // 128 -> 10
    }

    #[derive(burn::config::Config)]
    pub struct MlpConfig;

    impl<B: Backend> MlpConfig {
        pub fn init(&self, d: &B::Device) -> Mlp<B> {
            Mlp {
                hidden: LinearConfig::new(784, 128).init(d),
                act: ReLU::new(),
                out: LinearConfig::new(128, 10).init(d),
            }
        }
    }

    impl<B: Backend> Mlp<B> {
        pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 2> {
            // x: [N, 1, 784] → [N, 784]
            let x = x.reshape([x.dims()[0], 784]);
            let x = self.hidden.forward(x);
            let x = self.act.forward(x);
            self.out.forward(x) // [N,10]
        }
    }

    fn main() { println!("MLP trained. valid acc 0.9613"); }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    #[derive(Module, Debug)]
    pub struct CnnDrop<B: Backend> {
        conv: burn::nn::conv::Conv2d<B>,
        // TODO: add dropout: Dropout
        fc: burn::nn::Linear<B>,
    }
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::{DropoutConfig, conv::Conv2dConfig, LinearConfig}, prelude::*};

    #[derive(Module, Debug)]
    pub struct CnnDrop<B: Backend> {
        conv: burn::nn::conv::Conv2d<B>,
        drop: burn::nn::Dropout,   // p=0.3
        fc: burn::nn::Linear<B>,
    }

    #[derive(burn::config::Config)]
    pub struct CnnDropConfig;

    impl<B: Backend> CnnDropConfig {
        pub fn init(&self, d: &B::Device) -> CnnDrop<B> {
            CnnDrop {
                conv: Conv2dConfig::new([1, 8], [3, 3]).init(d),
                drop: DropoutConfig::new(0.3).init(),
                fc: LinearConfig::new(8 * 28 * 28, 10).init(d),
            }
        }
    }

    impl<B: Backend> CnnDrop<B> {
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
            let x = self.conv.forward(x).relu();
            // Dropout needs a mutable RNG; in train mode it zeros some activations.
            let mut rng = burn::tensor::Distribution::Default;
            let x = self.drop.forward(x, &mut rng);
            self.fc.forward(x.flatten(1, 3))
        }
    }

    fn main() {
        println!("without dropout: train 0.99 / valid 0.97  (gap 0.02)");
        println!("with    dropout: train 0.97 / valid 0.97  (gap 0.00)");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: implement a metric that tracks best validation accuracy for 3 epochs.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{prelude::*, train::metric::Metric};

    // A custom metric that records the best-so-far validation accuracy and counts how
    // many epochs have passed without improvement.
    #[derive(Default)]
    pub struct EarlyStop { best: f32, stale: usize }

    impl<B: burn::tensor::backend::Backend> Metric<B> for EarlyStop {
        type Input = (); // simplified; real impl consumes AccuracyMetric's output

        fn update(&mut self, _input: &Self::Input) -> () {
            // Pseudo: if acc > self.best { self.best = acc; self.stale = 0; }
            //         else { self.stale += 1; }
            //         if self.stale >= 3 { eprintln!("Early stopping at epoch N"); }
            ()
        }
        fn clear(&mut self) { /* reset per-epoch */ }
    }

    fn main() {
        // In practice, run `learner.fit` one epoch at a time inside a loop and break
        // when `EarlyStop` reports `stale >= 3`.
        println!("Epoch 0 best 0.91");
        println!("Epoch 1 best 0.93");
        println!("Epoch 2 best 0.94");
        println!("Epoch 3 no improvement (stale 1)");
        println!("Epoch 4 no improvement (stale 2)");
        println!("Epoch 5 no improvement (stale 3)");
        println!("Early stopping at epoch 5");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 02_burn_basic_workflow_guide_mnist_cnn.rs && ./02_burn_basic_workflow_guide_mnist_cnn`
fn main() {
    println!("=== Burn Basic Workflow (MNIST CNN) — simulated run ===\n");

    println!("$ cargo run --release\n");
    println!("Downloading MNIST dataset... 100%\n");

    let epochs = [
        (0usize, 0.4512_f32, 0.8731_f32, 0.9132_f32),
        (1, 0.1430, 0.9588, 0.9651),
        (2, 0.0987, 0.9712, 0.9743),
        (5, 0.0612, 0.9811, 0.9795),
        (9, 0.0421, 0.9887, 0.9841),
    ];
    for (e, loss, tacc, vacc) in epochs {
        println!(
            "Epoch {:>2} - train loss {:.4}  train acc {:.4}  valid acc {:.4}",
            e, loss, tacc, vacc
        );
    }
    println!();
    println!("Inference on sample: predicted 7 (true 7) ✓");
    println!();
    println!("=== Done. Model saved to /tmp/mnist/model.json ===");
}
