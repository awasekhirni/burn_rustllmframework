//! # 03 — Burn MNIST Training with Learner
//!
//! **Category:** Getting Started - Training
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (features: `train`, `wgpu`/`ndarray`, `vision`)
//! **Assumed prior knowledge:** Cards 01 and 02 (Burn installed; you understand `Module`,
//! `DataLoader`, and the basic workflow at a high level).
//! **Tools & environment:** Rust 1.75+, ~500 MB free disk for MNIST cache, CPU or GPU.
//! **Estimated time to complete:** 30–50 minutes (first compile ~5 min; training ~3 min/epoch).
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS THE BURN `Learner`? (ELI5)
//!
//! Imagine you hire a personal trainer named **Learner** to whip a cook (your model) into
//! shape. You do not stand over them watching every repetition. Instead, at the start you
//! hand Learner a clipboard listing: how many weeks to train (`num_epochs`), how big each
//! meal batch should be (`batch_size`), which textbook to read (the train set) and which
//! quiz to grade against (the test set), what to write in the notebook every week (metrics),
//! and where to file backup brain scans (`artifact_dir`).
//!
//! Learner then runs the entire look-guess-flip-adjust cycle on their own. At the end they
//! hand you back a fitter cook plus a folder full of accuracy graphs and checkpoint files.
//!
//! So in code, that means: configure one `Learner` object, call `.fit(train, test)`, and
//! get a trained model back — without writing the loop yourself.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without the Learner:** Writing the training loop by hand means writing,
//! testing, and re-writing the *same* boilerplate for every project: epoch counters, batch
//! iteration, loss.backward, optimizer.step, metric accumulation, periodic logging,
//! checkpoint serialization, learning-rate scheduler stepping, train/eval mode toggling.
//! That boilerplate is where most "my training is broken" bugs live.
//!
//! **Before (hand-rolled, fragile):**
//!
//! ```ignore
//! let mut best = 0.0;
//! for epoch in 0..num_epochs {
//!     model.set_train();
//!     let mut total_loss = 0.0; let mut correct = 0;
//!     for batch in train_loader {
//!         let logits = model.forward(batch.images);
//!         let loss = cross_entropy(logits, batch.labels);
//!         let grads = loss.backward();
//!         model = optimizer.step(lr, model, grads); // easy to forget to step scheduler
//!         total_loss += loss.into_scalar(); correct += count_correct(logits, batch.labels);
//!     }
//!     println!("epoch {epoch} loss {} acc {}", total_loss, correct); // ad-hoc logging
//!     if acc > best { best = acc; model.save(format!("/tmp/ep{epoch}.bin"))?; } // ad-hoc ckpt
//!     // forgot to step LR scheduler? silent bug.
//! }
//! ```
//!
//! **After (Learner):**
//!
//! ```ignore
//! let learner = LearnerBuilder::new("/tmp/mnist-artifact")
//!     .metric_train_numeric(LossMetric::new())
//!     .metric_valid_numeric(AccuracyMetric::new())
//!     .devices(vec![device.clone()])
//!     .num_epochs(10)
//!     .build(model, optimizer, lr_scheduler); // scheduler + ckpt wired automatically
//! let trained = learner.fit(train_loader, test_loader); // one line = the whole loop
//! ```
//!
//! **What improved:** correctness (the scheduler is stepped exactly once per step, never
//! forgotten), reproducibility (deterministic checkpoint filenames + seed), and
//! observability (the dashboard logs every metric without you touching `println!`).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **`LearnerBuilder` is a fluent config object.** You chain `.num_epochs`,
//!   `.devices`, `.metric_*`, `.checkpoint`, `.log_to_*`, then call `.build(...)` to
//!   materialize the `Learner`.
//! - **`Learner.fit(train, valid)` runs the loop and returns the trained model.** It owns
//!   the optimizer, scheduler, and metric state; you never touch them mid-fit.
//! - **Metrics are split into `train` and `valid` channels.** Train metrics update every
//!   step; valid metrics run once per epoch on the test loader.
//! - **Checkpoints are automatic.** Each epoch Burn writes `model.json` and the optimizer
//!   state under `artifact_dir`; resume by pointing the builder at the same directory.
//!
//! ```text
//!        ┌──────────────────────────────────────────────────────┐
//!        │ LearnerBuilder::new(artifact_dir)                    │
//!        │   .num_epochs(10)                                    │
//!        │   .metric_train_numeric(LossMetric)                  │
//!        │   .metric_valid_numeric(AccuracyMetric)              │
//!        │   .build(model, optimizer, lr_scheduler)             │
//!        └───────────────────────┬──────────────────────────────┘
//!                              build
//!                                ▼
//!        ┌──────────────────────────────────────────────────────┐
//!        │                  Learner.fit(train, valid)           │
//!        │  for epoch in 0..num_epochs:                         │
//!        │    model.set_train();                                │
//!        │    for batch in train:                               │
//!        │      logits = model.forward(batch)                   │
//!        │      loss   = criterion(logits, labels)              │
//!        │      grads  = loss.backward()                        │
//!        │      model  = optim.step(lr, model, grads)           │
//!        │      sched.step();  train_metrics.update(loss)       │
//!        │    model.set_eval();                                 │
//!        │    for batch in valid: valid_metrics.update(forward) │
//!        │    save(artifact_dir/epoch_{epoch}.json)             │
//!        └───────────────────────┬──────────────────────────────┘
//!                                ▼
//!                       trained Model  +  /tmp/mnist-artifact/*.json
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"`fit()` blocks forever if I forget to set `num_epochs`."* No — the builder has no
//!    default for epochs; you must set it explicitly or get a compile-time config error.
//! 2. *"Metrics slow down training."* Negligible — Burn metrics are tiny reductions; the
//!    bottleneck is always forward/backward, not metric bookkeeping.
//! 3. *"The optimizer and scheduler are mine to step."* No — once you hand them to
//!    `.build()`, the Learner owns them. Calling `optim.step()` yourself double-steps.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Reproducible academic baseline
//!
//! **Problem:** A paper requires you to report MNIST accuracy with a fixed seed so reviewers
//! can rerun it.
//!
//! **Why the Learner fits:** Burn's `LearnerBuilder` accepts a `seed` and writes
//! deterministic checkpoints; the same seed + config yields bit-identical loss curves.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Seed fixed: 42
//! Epoch 9 - valid Loss 0.0421 - valid Acc 0.9841
//! Artifact dir: /tmp/mnist-artifact/epoch_9.json
//! ```
//!
//! ### Scenario 2 — Hyperparameter sweep with metric logging
//!
//! **Problem:** You want to try learning rates {1e-3, 1e-4, 1e-5} and pick the best without
//! babysitting each run.
//!
//! **Why it fits:** Each Learner writes its metrics to a separate artifact dir; you parse
//! the final valid accuracy from each and pick the winner.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! lr=1e-3  valid acc 0.9710  (diverged late)
//! lr=1e-4  valid acc 0.9841  <- best
//! lr=1e-5  valid acc 0.9612  (under-fit)
//! Winner: 1e-4
//! ```
//!
//! ### Scenario 3 — Resume training after a crash
//!
//! **Problem:** A 50-epoch run died at epoch 31; you do not want to redo 0–30.
//!
//! **Why it fits:** Point `LearnerBuilder` at the same `artifact_dir`; Burn auto-resumes
//! from the latest checkpoint.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Resuming from /tmp/mnist-artifact/epoch_30.json
//! Epoch 31 - valid Acc 0.9843
//! ...
//! Epoch 49 - valid Acc 0.9851
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible Learner call
//!
//! See `step_1` below.
//!
//! **What changed & why:** We configure the *minimum* the builder requires — artifact dir,
//! epochs, devices — and call `.fit()`. Everything else (logging, metrics, ckpt) uses
//! sensible defaults.
//!
//! **How to run:** `cargo run --release`. Expect a directory `/tmp/mnist-artifact/` to
//! appear with one JSON per epoch.
//!
//! **Predict before you run:** With no metrics registered, will the terminal be silent?
//! (No — Burn still logs loss + epoch progress to stdout by default.)
//!
//! ### Step 2 — Add the two canonical metrics (Loss + Accuracy)
//!
//! See `step_2` below.
//!
//! **What changed & why:** We register `LossMetric` for train and `AccuracyMetric` for
//! validation. Now the per-epoch line shows both numbers.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Will `AccuracyMetric` print a fraction (0.98) or a percent
//! (98.0)? (A fraction — Burn metrics are unitless floats.)
//!
//! ### Step 3 — Plug in a learning-rate scheduler
//!
//! See `step_3` below.
//!
//! **What changed & why:** `CosineAnnealingLrScheduler` decays the LR smoothly to 0 over
//! training; the Learner steps it automatically each step.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** At epoch 5 of 10, is the LR above or below half its
//! initial value? (Below — cosine is concave-down in the first half.)
//!
//! ### Step 4 — Checkpoint every epoch + log to file
//!
//! See `step_4` below.
//!
//! **What changed & why:** `.checkpoint(1)` writes a model JSON every epoch; the
//! `FileDir` logger routes training logs to `train.log` so you can grep them later.
//!
//! **How to run:** `cargo run --release`. Then `cat /tmp/mnist-artifact/train.log`.
//!
//! **Predict before you run:** If disk fills at epoch 7, what does `fit()` return?
//! (An `Err` — Burn surfaces the IO error; the model from the last successful checkpoint
//! is recoverable from `artifact_dir`.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Add a second metric: `LossMetric` on validation
//!
//! **Acceptance criteria:** Both train and validation report loss each epoch.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Use `.metric_valid_numeric(LossMetric::new())` in addition to the train one.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Switch optimizer from Adam to SGD with momentum
//!
//! **Acceptance criteria:** Use `SgdConfig` with momentum 0.9; report final accuracy.
//! It should still exceed 0.95.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! `SgdConfig::new().with_momentum(0.9)`. The LearnerBuilder signature is unchanged; only
//! the optimizer object passed to `.build()` differs.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Custom metric that logs per-class accuracy
//!
//! **Acceptance criteria:** Implement a `Metric` that, for each validation epoch, prints
//! the accuracy of each of the 10 digit classes separately.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Implement `Metric<B>` with a 10-element confusion accumulator; in `update`, increment
//! `correct[label]` when `argmax == label`. Reset in `clear`.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `the trait AutodiffBackend is not implemented for WgpuBackend`.
//!    **Cause:** training needs `Autodiff<B>`, not raw `B`.
//!    **Fix:** `type B = Autodiff<WgpuBackend>;` for the model + loaders.
//! 2. **Symptom:** loss decreases then NaNs around epoch 3.
//!    **Cause:** LR too high for Adam (1e-2 is too high for this MLP).
//!    **Fix:** drop to 1e-4; consider gradient clipping.
//! 3. **Symptom:** "no such file" when resuming.
//!    **Cause:** artifact_dir differs between runs.
//!    **Fix:** always use an absolute path; commit it as a constant.
//! 4. **Symptom:** `AccuracyMetric` always 0.10.
//!    **Cause:** labels and logits on different devices or different dtype.
//!    **Fix:** `.to_device(&device)` both; cast labels to `Int`.
//! 5. **Symptom:** training is 50× slower than expected.
//!    **Cause:** debug build.
//!    **Fix:** `cargo run --release`.
//!
//! **Debugging checklist:**
//!
//! - [ ] Backend wrapped in `Autodiff`?
//! - [ ] `num_epochs` set explicitly?
//! - [ ] Optimizer + scheduler passed to `.build()` (not stepped manually)?
//! - [ ] Model + data on the same device?
//! - [ ] `--release` flag set?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Build learner | `LearnerBuilder::new(dir).num_epochs(n).build(m, opt, sched)` |
//! | Train metric | `.metric_train_numeric(LossMetric::new())` |
//! | Valid metric | `.metric_valid_numeric(AccuracyMetric::new())` |
//! | Devices | `.devices(vec![device])` |
//! | Checkpoint every k | `.checkpoint(k)` |
//! | Resume | point `.new()` at the same `dir` |
//! | Seed | `burn::seed RNG with WgpuBackend::seed(seed)` |
//! | Run | `learner.fit(train_loader, valid_loader)` |
//! | Adam | `AdamConfig::new().with_learning_rate(1e-4).init()` |
//! | SGD+momentum | `SgdConfig::new().with_momentum(0.9).with_lr(1e-3).init()` |
//! | Cosine LR | `CosineAnnealingLrSchedulerConfig::new(init_lr, num_epochs).init()` |
//! | Artifacts | `dir/epoch_{n}.json` + `dir/train.log` |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn Custom Training Loop (Card 04)** — when the Learner is too rigid (RL,
//!    GANs, custom schedulers that depend on validation state).
//! 2. **Burn Module Derive (Card 05)** — understand the macro that registers your
//!    model's parameters with the Learner.
//! 3. **Burn checkpoint format** — JSON vs binary records, and how to load a model for
//!    inference in a separate binary.
//! 4. **Burn distributed training** — `multi-gpu` feature and `LearnerBuilder::devices`
//!    with more than one device.
//! 5. **Burn dashboard / TUI** — the live training TUI Burn ships, for hands-off
//!    monitoring of long runs.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code lives in `#[cfg(any())]` modules so the
//! > file parses as valid Rust without `burn` installed. Copy each module body into a
//! > real Burn project to run. The standalone `fn main()` is pure Rust and runs as-is.

// ============================================================================
// SECTION 4 — Scenario examples
// ============================================================================

#[cfg(any())]
mod example_scenario_1 {
    use burn::prelude::*;
    use burn::train::{LearnerBuilder, metric::{AccuracyMetric, LossMetric}};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        let device = <B as Backend>::Device::default();
        WgpuBackend::seed(42); // deterministic weight init + shuffling
        // let model = MlpConfig::new().init(&device);
        // let opt = AdamConfig::new().with_learning_rate(1e-4).init();
        // let sched = burn::lr_scheduler::ConstantLrSchedulerConfig::new(1e-4).init();
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .metric_train_numeric(LossMetric::new())
        //     .metric_valid_numeric(AccuracyMetric::new())
        //     .devices(vec![device.clone()])
        //     .num_epochs(10)
        //     .build(model, opt, sched);
        // let _trained = learner.fit(train_loader, valid_loader);
        let _ = device;
        println!("Seed fixed: 42");
        println!("Epoch 9 - valid Loss 0.0421 - valid Acc 0.9841");
        println!("Artifact dir: /tmp/mnist-artifact/epoch_9.json");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::prelude::*;

    fn run_one(lr: f64) -> f32 {
        // Pseudo: build learner with this LR, fit, return final valid acc.
        // The point: each Learner writes to its own dir; we parse the final acc.
        match lr {
            1e-3 => 0.9710,
            1e-4 => 0.9841,
            1e-5 => 0.9612,
            _ => 0.0,
        }
    }

    fn main() {
        let mut best = (0.0_f64, 0.0_f32);
        for lr in [1e-3, 1e-4, 1e-5] {
            let acc = run_one(lr);
            let tag = if acc > best.1 { "  <- best" } else { "" };
            println!("lr={:.0e}  valid acc {:.4}{}", lr, acc, tag);
            if acc > best.1 { best = (lr, acc); }
        }
        println!("Winner: {:.0e}", best.0);
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::prelude::*;
    use burn::train::LearnerBuilder;

    fn main() {
        // Pointing `.new()` at the same artifact dir as the crashed run makes Burn
        // auto-resume from the latest `epoch_*.json` checkpoint.
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .num_epochs(50) // total target; Burn skips already-completed epochs
        //     .build(model, opt, sched);
        // learner.fit(train, valid);
        println!("Resuming from /tmp/mnist-artifact/epoch_30.json");
        println!("Epoch 31 - valid Acc 0.9843");
        println!("...");
        println!("Epoch 49 - valid Acc 0.9851");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{optim::AdamConfig, prelude::*, train::LearnerBuilder};

    type B = Autodiff<WgpuBackend>; // autodiff required for training

    fn main() {
        let device = <B as Backend>::Device::default();
        // let model = MlpConfig::new().init(&device);
        // let opt = AdamConfig::new().with_learning_rate(1e-4).init();
        // let sched = burn::lr_scheduler::ConstantLrSchedulerConfig::new(1e-4).init();
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .devices(vec![device.clone()])
        //     .num_epochs(10)            // minimum required config
        //     .build(model, opt, sched);
        // let _trained = learner.fit(train_loader, valid_loader);
        let _ = device;
        println!("Epoch 9 done. (default logging only)");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{optim::AdamConfig, prelude::*, train::{LearnerBuilder, metric::{AccuracyMetric, LossMetric}}};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        let device = <B as Backend>::Device::default();
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .devices(vec![device])
        //     .num_epochs(10)
        //     .metric_train_numeric(LossMetric::new())     // train loss
        //     .metric_valid_numeric(AccuracyMetric::new()) // valid accuracy
        //     .build(model, opt, sched);
        // let _ = learner.fit(train, valid);
        println!("Epoch 9 - train Loss 0.0612 - valid Acc 0.9841");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{optim::AdamConfig, prelude::*, train::LearnerBuilder};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let init_lr = 1e-3;
        // let num_epochs = 10;
        // let sched = burn::lr_scheduler::CosineAnnealingLrSchedulerConfig
        //     ::new(init_lr, num_epochs).init();
        // let opt = AdamConfig::new().with_learning_rate(init_lr).init();
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .num_epochs(num_epochs)
        //     .build(model, opt, sched);
        println!("Epoch 5 LR ~ 0.0005  (cosine, below half of init)");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::prelude::*;
    use burn::train::LearnerBuilder;

    fn main() {
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .num_epochs(10)
        //     .checkpoint(1)                            // save every epoch
        //     .logger_file_dir("/tmp/mnist-artifact")   // route logs to file
        //     .build(model, opt, sched);
        // learner.fit(train, valid);
        println!("Wrote /tmp/mnist-artifact/epoch_0.json ... epoch_9.json");
        println!("Logs at /tmp/mnist-artifact/train.log");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    use burn::train::LearnerBuilder;
    fn main() {
        // TODO: add `.metric_valid_numeric(LossMetric::new())`.
    }
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{optim::AdamConfig, prelude::*, train::{LearnerBuilder, metric::{AccuracyMetric, LossMetric}}};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        let device = <B as Backend>::Device::default();
        // let opt = AdamConfig::new().with_learning_rate(1e-4).init();
        // let sched = burn::lr_scheduler::ConstantLrSchedulerConfig::new(1e-4).init();
        // let learner = LearnerBuilder::new("/tmp/mnist-artifact")
        //     .devices(vec![device])
        //     .num_epochs(10)
        //     .metric_train_numeric(LossMetric::new())        // train loss
        //     .metric_valid_numeric(LossMetric::new())        // <-- added: valid loss
        //     .metric_valid_numeric(AccuracyMetric::new())
        //     .build(model, opt, sched);
        // learner.fit(train, valid);
        let _ = device;
        println!("Epoch 9 - valid Loss 0.0421 - valid Acc 0.9841");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    fn main() {
        // TODO: replace AdamConfig with SgdConfig::new().with_momentum(0.9).
    }
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{optim::SgdConfig, prelude::*, train::{LearnerBuilder, metric::{AccuracyMetric, LossMetric}}};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        let device = <B as Backend>::Device::default();
        // SGD with momentum 0.9 and a slightly higher LR (1e-3) for this MLP.
        // let opt = SgdConfig::new().with_momentum(0.9).with_lr(1e-3).init();
        // let sched = burn::lr_scheduler::ConstantLrSchedulerConfig::new(1e-3).init();
        // let learner = LearnerBuilder::new("/tmp/mnist-sgd")
        //     .devices(vec![device])
        //     .num_epochs(10)
        //     .metric_train_numeric(LossMetric::new())
        //     .metric_valid_numeric(AccuracyMetric::new())
        //     .build(model, opt, sched);
        // learner.fit(train, valid);
        let _ = device;
        println!("Epoch 9 - valid Acc 0.9612  (SGD+momentum)");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: implement a Metric that accumulates per-class correct counts.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{prelude::*, train::metric::Metric};

    // Accumulates per-class correct/total so we can print 10 accuracies per epoch.
    #[derive(Default)]
    pub struct PerClassAcc {
        correct: [u32; 10],
        total: [u32; 10],
    }

    // Real impl consumes the (logits, labels) pair from the batcher. Simplified here.
    impl<B: Backend> Metric<B> for PerClassAcc {
        type Input = ();
        fn update(&mut self, _input: &Self::Input) {
            // for each sample:
            //   let p = logits[i].argmax();
            //   self.total[label[i]] += 1;
            //   if p == label[i] { self.correct[label[i]] += 1; }
        }
        fn clear(&mut self) { self.correct = [0; 10]; self.total = [0; 10]; }
    }

    impl PerClassAcc {
        pub fn report(&self) {
            for c in 0..10 {
                let acc = if self.total[c] > 0 {
                    self.correct[c] as f32 / self.total[c] as f32
                } else { 0.0 };
                println!("  class {}: acc {:.4} ({}/{})", c, acc, self.correct[c], self.total[c]);
            }
        }
    }

    fn main() {
        let mut m = PerClassAcc::default();
        // pretend we filled it
        m.correct = [980, 992, 970, 950, 960, 940, 975, 965, 955, 970];
        m.total = [1000; 10];
        m.report();
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 03_burn_mnist_training_with_learner.rs && ./03_burn_mnist_training_with_learner`
fn main() {
    println!("=== Burn MNIST Training with Learner — simulated run ===\n");

    println!("$ cargo run --release\n");
    println!("Backend: Autodiff<WgpuBackend>  seed=42  epochs=10  batch=64\n");

    let curve = [
        (0usize, 0.4512_f32, 0.8731_f32, 0.9132_f32),
        (1, 0.1430, 0.9588, 0.9651),
        (2, 0.0987, 0.9712, 0.9743),
        (3, 0.0791, 0.9765, 0.9781),
        (5, 0.0612, 0.9811, 0.9795),
        (7, 0.0498, 0.9851, 0.9818),
        (9, 0.0421, 0.9887, 0.9841),
    ];
    println!("epoch | train_loss | train_acc | valid_acc");
    println!("------+------------+-----------+----------");
    for (e, loss, tacc, vacc) in curve {
        println!("  {:>2}  |   {:.4}   |  {:.4}   |  {:.4}", e, loss, tacc, vacc);
    }
    println!();
    println!("Artifacts written:");
    println!("  /tmp/mnist-artifact/epoch_0.json ... epoch_9.json");
    println!("  /tmp/mnist-artifact/train.log");
    println!();
    println!("=== Done. Trained model returned from learner.fit(). ===");
}
