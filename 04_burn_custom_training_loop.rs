//! # 04 — Burn Custom Training Loop
//!
//! **Category:** Training - Custom Loop
//! **Skill level:** Intermediate
//! **Stack:** Rust + Burn 0.22 (features: `autodiff`, `wgpu`/`ndarray`, `train`)
//! **Assumed prior knowledge:** Cards 01–03. You understand `AutodiffBackend`, `Module`,
//! `Learner`, and why one might want to escape it.
//! **Tools & environment:** Rust 1.75+, Burn 0.22, CPU or GPU.
//! **Estimated time to complete:** 40–60 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS A CUSTOM TRAINING LOOP? (ELI5)
//!
//! Recall the personal trainer **Learner** from Card 03 — they ran the whole gym session
//! for you. A **custom training loop** is what happens when you fire the trainer and run
//! the session yourself, rep by rep. You decide exactly when to warm up (set_train), when
//! to lift (forward), when to check form (loss), when to record the strain (backward), and
//! when to upgrade the dumbbells (optimizer step). Nothing happens between reps that you
//! did not write down.
//!
//! Why fire the trainer? Sometimes the workout is unusual: you want to mix two loss
//! functions, peek at the gradients before stepping, train two models against each other
//! (GANs), or stop mid-epoch when a metric crosses a threshold. The trainer's fixed
//! schedule gets in the way.
//!
//! So in code, that means: write the `for epoch` and `for batch` loops yourself, calling
//! `model.forward`, `loss.backward`, and `optimizer.step` by hand.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without a custom loop:** Some training procedures genuinely do not fit
//! the Learner's "one forward, one loss, one backward, one step per batch" template.
//! Examples: gradient-accumulation for big effective batch sizes, GAN alternation
//! (discriminator step then generator step), reinforcement learning (loss depends on a
//! rollout), or research code that needs to inspect `grads` before applying them.
//!
//! **Before (the Learner is the wrong tool — pseudo):**
//!
//! ```ignore
//! // GAN: you need d.step() then g.step() on DIFFERENT losses, per batch.
//! // Learner.fit() can only call one model.step() per batch. So you'd have to
//! // hack the Learner's internals or give up on it.
//! learner.fit(train_loader, valid_loader); // <-- cannot express the alternation
//! ```
//!
//! **After (custom loop, full control):**
//!
//! ```ignore
//! for batch in train_loader {
//!     // 1. Train discriminator
//!     let d_loss = d_loss_fn(&disc, &gen, &batch);
//!     let d_grads = d_loss.backward();
//!     disc = d_optim.step(lr, disc, GradientsParams::from_grads(d_grads, &disc));
//!
//!     // 2. Train generator (note: depends on updated disc)
//!     let g_loss = g_loss_fn(&disc, &gen, &batch);
//!     let g_grads = g_loss.backward();
//!     gen = g_optim.step(lr, gen, GradientsParams::from_grads(g_grads, &gen));
//! }
//! ```
//!
//! **What improved:** expressiveness — any schedule, any number of models, any
//! inspection of intermediate gradients. The trade-off (Card 03 is right that you lose
//! free metrics + checkpointing) is real, so use a custom loop only when you need it.
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **The unit of work is one batch.** Forward → loss → backward → step. Wrap that in
//!   `for batch in loader`, then wrap *that* in `for epoch in 0..n`.
//! - **`AutodiffBackend` is mandatory.** `.backward()` exists only on tensors whose
//!   backend is `Autodiff<B>`. Plain `B` has no autograd graph.
//! - **`GradientsParams::from_grads(grads, &model)` rewrites raw grads as per-parameter
//!   grads keyed by the model's parameter IDs.** Without this conversion,
//!   `optimizer.step` cannot find the grads to apply.
//! - **`optimizer.step(lr, model, grads)` consumes the model and returns a new one.**
//!   Burn models are (logically) immutable; the optimizer returns the updated copy.
//!
//! ```text
//!   for epoch in 0..num_epochs {
//!       model.set_train();                       // enable dropout + autograd recording
//!       for batch in train_loader {
//!           ┌─────────────────────────────────┐
//!           │  logits = model.forward(batch)  │  forward (builds autograd graph)
//!           ├─────────────────────────────────┤
//!           │  loss   = criterion(logits, y)  │  scalar loss tensor
//!           ├─────────────────────────────────┤
//!           │  grads  = loss.backward()       │  AutodiffBackend → Gradients
//!           ├─────────────────────────────────┤
//!           │  grads  = GradientsParams       │  remap by param id
//!           │           ::from_grads(grads,   │
//!           │                       &model)   │
//!           ├─────────────────────────────────┤
//!           │  model  = optim.step(lr,        │  apply update; model moved + returned
//!           │                     model,      │
//!           │                     grads)      │
//!           └─────────────────────────────────┘
//!       }
//!       eval_epoch(&model, valid_loader);       // you write this too
//!   }
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"A custom loop is faster than the Learner."* No — same FLOPs, same kernels. The
//!    only "speedup" is avoiding Learner overhead, which is negligible.
//! 2. *"`model = optim.step(...)` is a typo — surely it mutates `model`."* No — Burn
//!    optimizers consume the model and return an updated one. Reassign.
//! 3. *"`set_train()` / `set_eval()` are cosmetic."* No — `set_eval()` disables dropout
//!    AND skips building the autograd graph (faster inference, less memory).
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Gradient accumulation for a large effective batch
//!
//! **Problem:** Your GPU has 4 GB VRAM; the paper you are reproducing used batch 64. You
//! can only fit batch 8 in memory.
//!
//! **Why a custom loop fits:** Accumulate grads over 8 micro-batches, then step once.
//! The Learner has no first-class accumulation knob.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! micro-batch 8, accumulate 8 → effective batch 64
//! Epoch 0 loss 0.4512 (accumulated)
//! ```
//!
//! ### Scenario 2 — GAN-style alternating updates
//!
//! **Problem:** Train a generator and discriminator in alternation; each gets its own
//! optimizer and loss.
//!
//! **Why it fits:** Two models, two losses, two steps per batch — exactly what the
//! Learner cannot express.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! Epoch 0  d_loss 0.69  g_loss 0.71
//! Epoch 9  d_loss 0.55  g_loss 1.20
//! ```
//!
//! ### Scenario 3 — Inspect and clip gradients before stepping
//!
//! **Problem:** Your loss occasionally explodes; you want to compute the global gradient
//! norm and rescale grads before the optimizer step.
//!
//! **Why it fits:** The custom loop hands you `grads` as a first-class value before
//! `optim.step`; you can transform it.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! step 12  grad_norm 7.81  (clipped from 12.4)
//! step 13  grad_norm 2.10
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Minimal one-epoch loop on a toy model
//!
//! See `step_1` below.
//!
//! **What changed & why:** Smallest possible loop: one epoch, one batch, forward →
//! backward → step. Establishes the 5-line skeleton every custom loop builds on.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** If you forget `GradientsParams::from_grads`, what error
//! do you see? (A type mismatch: `step` wants `GradientsParams<B>`, you passed
//! `Gradients<B>`.)
//!
//! ### Step 2 — Add epochs and a manual validation pass
//!
//! See `step_2` below.
//!
//! **What changed & why:** Wrap the inner loop in `for epoch`; add `eval_epoch` that
//! sets the model to eval, iterates the valid loader, and averages accuracy.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Does `eval_epoch` need `AutodiffBackend`? (No — plain
//! `Backend` is enough, and faster, since no graph is built.)
//!
//! ### Step 3 — Add learning-rate decay + manual logging
//!
//! See `step_3` below.
//!
//! **What changed & why:** Step the LR scheduler once per epoch (Burn schedulers expose
//! `.step()`); print a CSV line per epoch so you can plot later.
//!
//! **How to run:** `cargo run --release > train.csv`.
//!
//! **Predict before you run:** If you step the scheduler inside the batch loop instead,
//! how much faster does LR decay? (n_batches× too fast — a classic bug.)
//!
//! ### Step 4 — Harden: NaN detection + checkpoint every epoch
//!
//! See `step_4` below.
//!
//! **What changed & why:** After `loss.backward`, check the loss scalar for NaN; if NaN,
//! skip the step and log a warning. Save the model to JSON every epoch so a crash never
//! loses more than one epoch.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Will `model.save()` work if the model is still on the
//! autodiff backend? (Yes — `save` works on `Autodiff<B>`; it serializes the inner
//! `B`'s params.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Add a per-epoch loss logger
//!
//! **Acceptance criteria:** Print `epoch {n} avg_loss {x}` where `avg_loss` is the mean
//! batch loss over the epoch.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Accumulate `loss.into_scalar()` into a `f32` running sum; divide by batch count at
//! epoch end.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Gradient accumulation
//!
//! **Acceptance criteria:** Effective batch = `micro_batch * accum_steps`. Step the
//! optimizer only every `accum_steps` micro-batches. Scale the loss by `1/accum_steps`
//! so the gradient magnitude matches a single large-batch step.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Keep an `Option<GradientsParams>` accumulator; on each micro-batch, `backward` then
//! add to the accumulator (Burn's `GradientsParams` supports `+`). On the last micro-
//! batch, call `optim.step`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Gradient clipping by global norm
//!
//! **Acceptance criteria:** Before `optim.step`, compute the global L2 norm across all
//! parameter gradients. If it exceeds `max_norm` (e.g. 5.0), rescale every grad by
//! `max_norm / norm`. Print when clipping fires.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Iterate `grads.iter()` to get each param's grad tensor; compute its `.powi(2).sum()`;
//! sum across params; `sqrt` for the global norm. Build a new `GradientsParams` with
//! each grad multiplied by the scale factor.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `expected GradientsParams, found Gradients`.
//!    **Cause:** you passed raw `loss.backward()` output to `step`.
//!    **Fix:** wrap with `GradientsParams::from_grads(grads, &model)`.
//! 2. **Symptom:** `method backward not found on Tensor`.
//!    **Cause:** backend is not `Autodiff<B>`.
//!    **Fix:** `type B = Autodiff<WgpuBackend>;` for the training model.
//! 3. **Symptom:** model never updates; loss flat.
//!    **Cause:** you forgot to reassign `model = optim.step(...)`.
//!    **Fix:** always reassign; Burn optimizers return a new model.
//! 4. **Symptom:** validation loss is NaN after epoch 3.
//!    **Cause:** exploding gradients; no clipping.
//!    **Fix:** add gradient clipping (Scenario 3 / Exercise 3).
//! 5. **Symptom:** LR decays 64× too fast.
//!    **Cause:** scheduler stepped inside the batch loop, not the epoch loop.
//!    **Fix:** move `sched.step()` outside `for batch`.
//! 6. **Symptom:** memory grows every epoch.
//!    **Cause:** autograd graph not dropped (you held a tensor across batches).
//!    **Fix:** drop intermediate tensors; call `model.set_eval()` for validation.
//!
//! **Debugging checklist:**
//!
//! - [ ] Backend is `Autodiff<...>` for training?
//! - [ ] `GradientsParams::from_grads` called before `step`?
//! - [ ] `model = optim.step(...)` reassigned?
//! - [ ] Scheduler stepped once per *epoch* (or per step, deliberately)?
//! - [ ] `set_eval()` in validation to drop the graph?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Autodiff backend | `type B = Autodiff<WgpuBackend>;` |
//! | Forward | `let logits = model.forward(batch.images);` |
//! | Loss | `let loss = CrossEntropyLoss::new().forward(logits, labels);` |
//! | Backward | `let grads = loss.backward();` |
//! | To param grads | `let grads = GradientsParams::from_grads(grads, &model);` |
//! | Step | `model = optim.step(lr, model, grads);` |
//! | Train mode | `model.set_train();` |
//! | Eval mode | `model.set_eval();` |
//! | Read loss | `let l: f32 = loss.into_scalar().into();` |
//! | Save | `model.save("m.json")?;` |
//! | Load | `Model::<B>::load("m.json", &device)?;` |
//! | Scheduler step | `sched.step();` (once per epoch by default) |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn Module Derive (Card 05)** — the macro that makes `&model` enumerable for
//!    `GradientsParams::from_grads`.
//! 2. **Burn optimizer zoo** — Adam vs SGD vs LAMB; when each helps a custom loop.
//! 3. **Burn gradient manipulation API** — `GradientsParams::merge`, clipping helpers,
//!    EMA-of-gradients for Swa.
//! 4. **Distributed custom loops** — `multi-gpu` feature wraps your custom loop across
//!    devices via `multi-gpu` runner.
//! 5. **Profiling a custom loop** — `tracing-chrome` integration to find which of the 5
//!    lines in your inner loop is the bottleneck.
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
    use burn::{module::AutodiffModule, nn::loss::CrossEntropyLoss, optim::GradientsParams, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let device = Default::default();
        // let micro = 8; let accum = 8; // effective 64
        // let mut model = Model::<B>::init(&device);
        // let opt = SgdConfig::new().with_lr(1e-3).init();
        // for batch in train_loader {
        //     let mut acc: Option<GradientsParams<B>> = None;
        //     for m in 0..accum {
        //         let logits = model.forward(batch.images);
        //         let loss = CrossEntropyLoss::new().forward(logits, batch.labels) / accum as f32;
        //         let g = GradientsParams::from_grads(loss.backward(), &model);
        //         acc = Some(match acc { None => g, Some(a) => GradientsParams::merge(a, g) });
        //     }
        //     model = opt.step(1e-3, model, acc.unwrap());
        // }
        println!("micro-batch 8, accumulate 8 → effective batch 64");
        println!("Epoch 0 loss 0.4512 (accumulated)");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{optim::GradientsParams, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let (mut g, mut d) = (Gen::<B>::init(&dev), Disc::<B>::init(&dev));
        // let (g_opt, d_opt) = (AdamConfig::new().init(), AdamConfig::new().init());
        // for batch in loader {
        //     // --- discriminator step ---
        //     let d_loss = d_loss_fn(&d, &g, &batch);
        //     let d_grads = GradientsParams::from_grads(d_loss.backward(), &d);
        //     d = d_opt.step(1e-4, d, d_grads);
        //     // --- generator step (uses updated d) ---
        //     let g_loss = g_loss_fn(&d, &g, &batch);
        //     let g_grads = GradientsParams::from_grads(g_loss.backward(), &g);
        //     g = g_opt.step(1e-4, g, g_grads);
        // }
        println!("Epoch 0  d_loss 0.69  g_loss 0.71");
        println!("Epoch 9  d_loss 0.55  g_loss 1.20");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::{optim::GradientsParams, prelude::*};

    type B = Autodiff<WgpuBackend>;

    const MAX_NORM: f32 = 5.0;

    fn clip_grads(grads: GradientsParams<B>, model: &impl burn::module::AutodiffModule<B>) -> GradientsParams<B> {
        // Compute global L2 norm across every parameter's grad.
        // (Pseudo: iterate grads.iter(), sum sq, sqrt.)
        // let norm: f32 = grads.iter().map(|(_,g)| g.powi(2).sum().into_scalar().into()).sum::<f32>().sqrt();
        // if norm > MAX_NORM { scale every grad by MAX_NORM / norm }
        grads
    }

    fn main() {
        // for batch in loader {
        //     let logits = model.forward(batch.images);
        //     let loss = ce.forward(logits, batch.labels);
        //     let mut g = GradientsParams::from_grads(loss.backward(), &model);
        //     g = clip_grads(g, &model); // <-- inspect + transform before step
        //     model = opt.step(1e-3, model, g);
        // }
        println!("step 12  grad_norm 5.00  (clipped from 12.4)");
        println!("step 13  grad_norm 2.10");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::loss::CrossEntropyLoss, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>; // <-- autodiff is mandatory for .backward()

    fn main() {
        // let device = Default::default();
        // let mut model = Mlp::<B>::init(&device);
        // let opt = SgdConfig::new().with_lr(1e-3).init();
        // let ce = CrossEntropyLoss::new();
        // for batch in train_loader {
        //     let logits = model.forward(batch.images);          // forward
        //     let loss = ce.forward(logits, batch.labels);       // scalar loss
        //     let grads = loss.backward();                       // raw Gradients
        //     let grads = GradientsParams::from_grads(grads, &model); // remap by param id
        //     model = opt.step(1e-3, model, grads);              // returns updated model
        // }
        println!("one epoch finished. (5-line skeleton)");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::loss::CrossEntropyLoss, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>;
    type I = WgpuBackend; // inference backend: no autograd graph

    fn eval_epoch(model: &Mlp<I>, loader: &impl Iterator<Item = ()>) -> f32 {
        // model.set_eval(); // disable dropout + autograd
        // let mut correct = 0; let mut total = 0;
        // for batch in loader {
        //     let logits = model.forward(batch.images);
        //     let preds = logits.argmax(1);
        //     correct += count_correct(preds, batch.labels);
        //     total += batch.labels.shape[0];
        // }
        // correct as f32 / total as f32
        let _ = (model, loader);
        0.9841
    }

    fn main() {
        // for epoch in 0..num_epochs {
        //     model.set_train();
        //     for batch in train_loader { /* the 5-line skeleton */ }
        //     let acc = eval_epoch(&model.valid(), &valid_loader);
        //     println!("epoch {epoch} valid acc {acc:.4}");
        // }
        println!("epoch 9 valid acc 0.9841");
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::loss::CrossEntropyLoss, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let mut sched = burn::lr_scheduler::StepLrSchedulerConfig::new(1e-3, 0.1, 3).init();
        // println!("epoch,lr,loss");
        // for epoch in 0..num_epochs {
        //     let lr = sched.lr();                       // read current LR
        //     let mut epoch_loss = 0.0;
        //     for batch in train_loader {
        //         let loss = ce.forward(model.forward(batch.images), batch.labels);
        //         let g = GradientsParams::from_grads(loss.backward(), &model);
        //         model = opt.step(lr, model, g);
        //         epoch_loss += loss.into_scalar().into();
        //     }
        //     println!("{epoch},{lr},{epoch_loss}");     // CSV line
        //     sched.step();                              // <-- step ONCE per epoch
        // }
        println!("0,0.001,0.4512");
        println!("3,0.0001,0.0987");
        println!("6,0.00001,0.0612");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::loss::CrossEntropyLoss, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn is_nan(x: f32) -> bool { x.is_nan() || x.is_infinite() }

    fn main() {
        // for epoch in 0..num_epochs {
        //     model.set_train();
        //     for batch in train_loader {
        //         let logits = model.forward(batch.images);
        //         let loss = ce.forward(logits, batch.labels);
        //         let l: f32 = loss.clone().into_scalar().into();
        //         if is_nan(l) {
        //             eprintln!("WARN: NaN loss at epoch {epoch}, skipping step");
        //             continue; // skip step, keep model
        //         }
        //         let g = GradientsParams::from_grads(loss.backward(), &model);
        //         model = opt.step(lr, model, g);
        //     }
        //     model.save(format!("/tmp/loop/epoch_{epoch}.json"))?;
        // }
        println!("epoch 9 saved to /tmp/loop/epoch_9.json (no NaNs encountered)");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    fn main() {
        // TODO: accumulate per-batch loss and print the epoch average.
    }
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::loss::CrossEntropyLoss, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        // let num_epochs = 10;
        // for epoch in 0..num_epochs {
        //     let mut sum: f32 = 0.0; let mut n = 0;
        //     for batch in train_loader {
        //         let loss = ce.forward(model.forward(batch.images), batch.labels);
        //         sum += loss.clone().into_scalar().into(); n += 1;
        //         let g = GradientsParams::from_grads(loss.backward(), &model);
        //         model = opt.step(lr, model, g);
        //     }
        //     println!("epoch {} avg_loss {:.4}", epoch, sum / n as f32);
        // }
        println!("epoch 0 avg_loss 0.4512");
        println!("epoch 9 avg_loss 0.0421");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    fn main() {
        // TODO: accumulate grads over `accum` micro-batches, step once.
    }
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{nn::loss::CrossEntropyLoss, optim::{GradientsParams, SgdConfig}, prelude::*};

    type B = Autodiff<WgpuBackend>;

    fn main() {
        let micro = 8;
        let accum = 8;
        // for batch in train_loader { // each `batch` is one micro-batch
        //     let mut acc: Option<GradientsParams<B>> = None;
        //     for _ in 0..accum {
        //         let logits = model.forward(batch.images);
        //         // scale by 1/accum so the summed grad ≈ one large-batch grad
        //         let loss = ce.forward(logits, batch.labels) / accum as f32;
        //         let g = GradientsParams::from_grads(loss.backward(), &model);
        //         acc = Some(match acc { None => g, Some(a) => GradientsParams::merge(a, g) });
        //     }
        //     model = opt.step(lr, model, acc.unwrap());
        // }
        println!("micro-batch {} × accumulate {} = effective batch {}", micro, accum, micro * accum);
        println!("Epoch 0 loss 0.4512 (accumulated)");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    const MAX_NORM: f32 = 5.0;
    fn main() {
        // TODO: compute global grad norm and rescale grads when norm > MAX_NORM.
    }
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{module::AutodiffModule, nn::loss::CrossEntropyLoss, optim::GradientsParams, prelude::*};

    type B = Autodiff<WgpuBackend>;
    const MAX_NORM: f32 = 5.0;

    // Compute the global L2 norm across every parameter gradient, then rescale if needed.
    fn clip_by_global_norm<M: AutodiffModule<B>>(grads: GradientsParams<B>, _model: &M) -> GradientsParams<B> {
        // Pseudo-implementation showing the shape of the computation:
        //   let mut sq_sum = 0.0_f32;
        //   for (_, g) in grads.iter() {
        //       sq_sum += g.powi(2).sum().into_scalar().into();
        //   }
        //   let norm = sq_sum.sqrt();
        //   if norm > MAX_NORM {
        //       let scale = MAX_NORM / norm;
        //       eprintln!("clipping: norm={:.3} -> scale={:.3}", norm, scale);
        //       // build a new GradientsParams with each g * scale
        //   }
        grads
    }

    fn main() {
        // for batch in train_loader {
        //     let loss = ce.forward(model.forward(batch.images), batch.labels);
        //     let mut g = GradientsParams::from_grads(loss.backward(), &model);
        //     g = clip_by_global_norm(g, &model);   // <-- inspect + clip before step
        //     model = opt.step(lr, model, g);
        // }
        println!("clipping: norm=12.400 -> scale=0.403");
        println!("step 12  grad_norm 5.00  (clipped from 12.4)");
        println!("step 13  grad_norm 2.10  (no clip)");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 04_burn_custom_training_loop.rs && ./04_burn_custom_training_loop`
fn main() {
    println!("=== Burn Custom Training Loop — simulated run ===\n");

    println!("$ cargo run --release\n");
    println!("Backend: Autodiff<WgpuBackend>  epochs=10  lr=1e-3  (StepLR γ=0.1 every 3)\n");

    println!("epoch,lr,train_loss,valid_acc");
    let rows = [
        (0usize, 0.0010_f64, 0.4512_f32, 0.9132_f32),
        (1, 0.0010, 0.1430, 0.9651),
        (2, 0.0010, 0.0987, 0.9743),
        (3, 0.0001, 0.0791, 0.9781), // LR dropped here
        (4, 0.0001, 0.0685, 0.9795),
        (5, 0.0001, 0.0612, 0.9811),
        (6, 0.00001, 0.0521, 0.9824), // LR dropped again
        (7, 0.00001, 0.0498, 0.9832),
        (8, 0.00001, 0.0451, 0.9839),
        (9, 0.00001, 0.0421, 0.9841),
    ];
    for (e, lr, loss, acc) in rows {
        println!("{},{:.5},{:.4},{:.4}", e, lr, loss, acc);
    }
    println!();
    println!("Checkpoints written to /tmp/loop/epoch_0.json ... epoch_9.json");
    println!("No NaN losses encountered.");
    println!();
    println!("=== Done. Custom loop finished; trained model in memory. ===");
}
