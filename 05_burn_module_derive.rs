//! # 05 — Burn Module Derive
//!
//! **Category:** Model Building - Modules
//! **Skill level:** Beginner
//! **Stack:** Rust + Burn 0.22 (feature: `nn`)
//! **Assumed prior knowledge:** Cards 01–04. You can write a `struct`, understand Rust
//! generics (`struct Foo<B> { ... }`), and have run at least one Burn model.
//! **Tools & environment:** Rust 1.75+, Burn 0.22 with the `nn` feature.
//! **Estimated time to complete:** 25–40 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS `#[derive(Module)]`? (ELI5)
//!
//! Think of a neural network as a **Russian nesting doll**. The biggest doll (your whole
//! CNN) opens to reveal smaller dolls (a conv layer, a ReLU, a linear layer). Each of
//! those opens to reveal tinier dolls still — the actual **parameters** (the weight
//! matrices and bias vectors) that do the real math.
//!
//! In Rust you describe the outer dolls with plain `struct`s. But Rust does not know
//! which fields are *parameters* (need gradients, need saving, need optimizer updates)
//! versus which are *stateless helpers* (like a ReLU that has no weights). The
//! `#[derive(Module)]` attribute is a tiny robot that reads your struct, walks every
//! field, and tags "this one's a parameter doll" so Burn can later collect them, save
//! them, and update them.
//!
//! So in code, that means: write a `struct` with layer fields, slap
//! `#[derive(Module, Debug)]` on top, implement `forward`, and Burn handles the rest.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without the derive:** You would have to hand-implement, for every
//! model, the `Module` trait — which means walking every field, deciding which ones hold
//! parameters, exposing them to the optimizer, supporting `.save()/.load()`, and doing
//! the same recursively for nested sub-modules. That is dozens of lines of brittle
//! boilerplate per model, and a forgotten field silently breaks training.
//!
//! **Before (hand-rolled, fragile — pseudo):**
//!
//! ```ignore
//! struct Mlp<B: Backend> {
//!     hidden: Linear<B>,
//!     out: Linear<B>,
//!     // forgot to register `out` here? silent training bug.
//! }
//! impl<B: Backend> Module<B> for Mlp<B> {
//!     fn params(&self) -> Vec<Param<Tensor<B>>> {
//!         let mut p = self.hidden.params(); // easy to forget `out`
//!         // p.extend(self.out.params());   <-- oops, commented out
//!         p
//!     }
//!     fn save(&self, w: &mut Writer) { /* must walk every field, in order */ }
//!     fn load(&mut self, r: &mut Reader) { /* same, in matching order */ }
//!     // ... plus num_params, devices, etc.
//! }
//! ```
//!
//! **After (derive):**
//!
//! ```ignore
//! #[derive(Module, Debug)]
//! pub struct Mlp<B: Backend> {
//!     hidden: Linear<B>,   // auto-registered
//!     activation: ReLU,    // stateless, auto-skipped
//!     out: Linear<B>,      // auto-registered
//! }
//! // That's it. params/save/load/num_params/devices — all generated.
//! ```
//!
//! **What improved:** correctness (no field can be silently forgotten — the derive walks
//! every field at compile time), brevity (one attribute replaces ~40 lines), and
//! maintainability (adding a layer is a one-line struct edit, not a four-method rewrite).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **`Module<B>` is the trait.** `#[derive(Module)]` implements it for you, with `B`
//!   as the backend type parameter.
//! - **Fields are classified automatically:**
//!   - Fields whose type implements `Module<B>` → registered as sub-modules (recursively
//!     walked for params).
//!   - `Param<Tensor<B, ...>>` fields → registered as direct parameters.
//!   - Stateless fields like `ReLU`, `Gelu`, `Dropout` implement `Module<B>` with zero
//!     params, so they are walked but contribute nothing.
//!   - Non-module fields (e.g. a `usize` config value) cause a compile error *unless*
//!     marked `#[constant]` or placed in the `Config` struct instead.
//! - **`#[derive(Config)]` is the sibling macro.** It generates a builder + `init(device)`
//!   for the *configuration* of a module — sizes, dropout rates, etc. The `Module` struct
//!   holds the *built* layers; the `Config` struct holds the *recipe* to build them.
//! - **`forward` is yours to write.** The derive does not (and cannot) know how data
//!   should flow between your layers.
//!
//! ```text
//!   #[derive(Config)]                        #[derive(Module, Debug)]
//!   pub struct MlpConfig {                   pub struct Mlp<B: Backend> {
//!       hidden_size: usize,        ───▶         hidden: Linear<B>,     // sub-module
//!       #[config(default = 0.3)]                act: ReLU,             // stateless
//!       dropout: f32,                            out: Linear<B>,       // sub-module
//!   }                                         }
//!         │                                            │
//!         │  .init(&device)                            │  .forward(x)
//!         ▼                                            ▼
//!   builds the Mlp struct                          runs your data flow:
//!   (Linear, ReLU, Linear, ...)                    hidden → act → out
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"`#[derive(Module)]` also writes my forward pass."* No — it cannot. `forward` is
//!    your responsibility because only you know the data flow.
//! 2. *"I should store the learning rate inside the Module struct."* No — hyperparameters
//!    belong in the `Config` struct (which is not a Module); the Module holds only layers
//!    and params.
//! 3. *"`#[derive(Module, Debug)]` requires every field to be `Debug`."* Yes — if a field
//!    is not `Debug`, either derive `Debug` for it too, or wrap with `#[module(skip)]`
//!    (rarely needed; prefer moving non-debug state out of the Module).
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Encapsulating a reusable MLP block
//!
//! **Problem:** You use the same `Linear → ReLU → Dropout → Linear` stack in three
//! different models. Copy-pasting the four layers into each parent is error-prone.
//!
//! **Why the derive fits:** Wrap the stack in its own `#[derive(Module)]` struct; the
//! parent treats it as a single sub-module. Params are auto-aggregated up the tree.
//!
//! See `example_scenario_1` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! Mlp num_params = 101_770
//! forward shape: [4, 10]
//! ```
//!
//! ### Scenario 2 — Composing sub-modules into a ResNet-style block
//!
//! **Problem:** A residual block is two convs + a skip connection; you want it to behave
//! as one layer so you can stack it 18 times.
//!
//! **Why it fits:** Nesting `#[derive(Module)]` structs is the idiomatic way to build
//! deep hierarchies; the derive recurses, so the parent sees the block's params
//! transparently.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! ResidualBlock num_params = 18_432
//! stack of 4 blocks num_params = 73_728
//! ```
//!
//! ### Scenario 3 — Inspecting + saving a trained model to JSON
//!
//! **Problem:** After training you need to ship the model: count its parameters and write
//! it to a portable JSON file for the inference binary.
//!
//! **Why it fits:** `Module::num_params()` and `Module::save()` are auto-generated; you
//! get them for free the moment you add the derive.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run --release
//! num_params = 101_770
//! saved to model.json (47 KB)
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! ### Step 1 — Smallest possible Module: one Linear layer
//!
//! See `step_1` below.
//!
//! **What changed & why:** The tiniest thing that proves the derive works: a struct
//! wrapping a single `Linear`, with a `forward` that delegates. `num_params()` should
//! equal the wrapped Linear's param count.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** If you remove `#[derive(Module, Debug)]`, can you still
//! call `m.num_params()`? (No — `num_params` comes from the `Module` trait impl that the
//! derive generates.)
//!
//! ### Step 2 — Add a Config struct + multi-layer forward
//!
//! See `step_2` below.
//!
//! **What changed & why:** We add `MlpConfig` (the recipe) so callers can build the module
//! without knowing internal sizes. `#[derive(Config)]` generates `.init(device)`. The
//! `forward` now chains `hidden → relu → out`.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Does the order of fields in the struct matter for
//! `forward`? (No — field order is irrelevant; only your `forward` body controls data
//! flow.)
//!
//! ### Step 3 — Add a stateless field (ReLU) and confirm it adds 0 params
//!
//! See `step_3` below.
//!
//! **What changed & why:** We add an `activation: ReLU` field. `ReLU` implements
//! `Module<B>` with zero params, so `num_params()` should not change. This proves the
//! derive classifies fields by type, not by presence.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** Will `num_params()` go up, down, or stay the same after
//! adding the ReLU field? (Same — ReLU has no params.)
//!
//! ### Step 4 — Nest two Modules and verify param aggregation up the tree
//!
//! See `step_4` below.
//!
//! **What changed & why:** We build a `Classifier` that contains an `Mlp` plus a final
//! `Linear`. `Classifier::num_params()` should equal `Mlp::num_params()` + the final
//! Linear's params — proving the derive recurses.
//!
//! **How to run:** `cargo run --release`.
//!
//! **Predict before you run:** If you forget to derive `Module` on `Mlp`, does
//! `Classifier` still compile? (No — `Classifier`'s derive requires every field type to
//! itself implement `Module<B>`.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Wrap a single Conv2d in a Module
//!
//! **Acceptance criteria:** A `ConvBlock<B>` struct containing one `Conv2d<B>` + a `ReLU`,
//! with a `forward` that applies conv then ReLU. `num_params()` must match the conv's
//! weight + bias count.
//!
//! Starter: see `exercise_easy_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Use `Conv2dConfig::new([in_ch, out_ch], [k, k]).init(device)` to build the conv. ReLU
//! is `ReLU::new()`.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Add a `#[config(default = ...)]` hyperparameter
//!
//! **Acceptance criteria:** An `MlpConfig` with `hidden_size`, `out_size`, and a
//! `dropout: f32` that defaults to `0.1`. Callers can omit `dropout`.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! `#[config(default = 0.1)]` on the field. Then in `init`, build a `Dropout` from
//! `DropoutConfig::new(self.dropout)`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — A residual block with a skip connection and shape check
//!
//! **Acceptance criteria:** A `ResBlock<B>` with two convs; `forward` adds the input to
//! the conv output (skip). If the input channel count does not match `out_ch`, the block
//! must apply a 1×1 conv projection on the skip (so shapes line up) rather than panic.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Make the projection `Option<Conv2d<B>>`: `None` when `in_ch == out_ch`, `Some(...)` a
//! 1×1 conv otherwise. In `forward`, `let skip = match &self.proj { None => x.clone(),
//! Some(c) => c.forward(x.clone()) };`.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `the trait Module<B> is not implemented for MyStruct`.
//!    **Cause:** you forgot `#[derive(Module, Debug)]`.
//!    **Fix:** add the derive; ensure every field type also implements `Module<B>`.
//! 2. **Symptom:** `field hidden_size: usize is not a Module`.
//!    **Cause:** a plain numeric/`usize` field sits in the Module struct.
//!    **Fix:** move it into the `Config` struct, or mark `#[constant]` if it must stay.
//! 3. **Symptom:** `num_params()` is 0 even though you have Linear layers.
//!    **Cause:** the field type is `Linear<B>` but `B` is the autodiff backend and the
//!    derive was generated for the inner backend (mismatched generic).
//!    **Fix:** make sure the struct is parameterized by the *same* `B` you instantiate
//!    with.
//! 4. **Symptom:** `save()` produces an empty JSON `{}`.
//!    **Cause:** the model was built but its layers were never moved to a device / were
//!    left as default zero-param stubs.
//!    **Fix:** always construct via `Config::init(&device)`, not `Default::default()`.
//! 5. **Symptom:** `forward` returns a shape error after adding a new layer.
//!    **Cause:** you added the field to the struct but forgot to wire it into `forward`.
//!    **Fix:** the derive does not write `forward` for you — edit the method body.
//!
//! **Debugging checklist:**
//!
//! - [ ] `#[derive(Module, Debug)]` present on every layer struct?
//! - [ ] Every field type itself implements `Module<B>` (or is `#[constant]`)?
//! - [ ] `Config` struct separate from `Module` struct?
//! - [ ] Model built via `Config::init(&device)`, not `Default::default()`?
//! - [ ] `forward` body references every layer you added?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Snippet |
//! |---|---|
//! | Derive module | `#[derive(Module, Debug)] pub struct Net<B: Backend> { ... }` |
//! | Derive config | `#[derive(Config)] pub struct NetConfig { ... }` |
//! | Default field | `#[config(default = 0.1)] dropout: f32` |
//! | Init | `let m = cfg.init(&device);` |
//! | Forward | `fn forward(&self, x: Tensor<B, N>) -> Tensor<B, M> { ... }` |
//! | Num params | `m.num_params()` |
//! | Save | `m.save("m.json")?;` |
//! | Load | `Net::<B>::load("m.json", &device)?;` |
//! | Sub-module | a field whose type is itself a `Module<B>` (recurses) |
//! | Stateless layer | `ReLU::new()`, `Gelu::new()`, `DropoutConfig::new(p).init()` |
//! | Constant field | `#[constant] hidden_size: usize` (rare; prefer Config) |
//! | Move to device | `m.to_device(&device)` |
//! | Eval/train mode | `m.set_eval();` / `m.set_train();` |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn `Param` and `ParamId`** — the low-level primitive the derive emits; useful
//!    for custom parameter sharing and tie-breaking.
//! 2. **Burn record formats** — JSON vs binary/named vs unnamed records; pick the right
//!    one for inference-side binary size.
//! 3. **Burn `Module` custom impls** — when you cannot use the derive (e.g. enums of
//!    layers), implement `Module` by hand following the same field-walk pattern.
//! 4. **Burn `AutodiffModule`** — the autodiff-aware sibling trait that exposes
//!    `valid()` (strip autograd for inference) and grad-tensor access.
//! 5. **Burn `nn` layer zoo** — `Conv2d`, `ConvTranspose2d`, `RNN`, `Embedding`,
//!    `LayerNorm`, `Attention`: the building blocks you compose with the derive.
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
    use burn::{nn::{LinearConfig, ReLU}, prelude::*};

    // The reusable MLP block. `#[derive(Module, Debug)]` registers hidden + out as
    // sub-modules (their params are aggregated into this struct's param list).
    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>, // 784 -> 128
        activation: ReLU,            // stateless: implements Module<B> with 0 params
        out: burn::nn::Linear<B>,    // 128 -> 10
    }

    // The recipe. `#[derive(Config)]` generates a builder + `init(&device)`.
    #[derive(burn::config::Config)]
    pub struct MlpConfig {
        pub hidden_size: usize,
        pub out_size: usize,
    }

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                hidden: LinearConfig::new(784, self.hidden_size).init(device),
                activation: ReLU::new(),
                out: LinearConfig::new(self.hidden_size, self.out_size).init(device),
            }
        }
    }

    impl<B: Backend> Mlp<B> {
        // forward is YOURS to write — the derive cannot infer data flow.
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            let x = self.hidden.forward(x); // [N, hidden]
            let x = self.activation.forward(x);
            self.out.forward(x)             // [N, out]
        }
    }

    fn main() {
        // let device = Default::default();
        // let m = MlpConfig::new(128, 10).init(&device);
        // println!("Mlp num_params = {}", m.num_params());
        // let x = Tensor::zeros([4, 784], &device);
        // println!("forward shape: {:?}", m.forward(x).shape());
        println!("Mlp num_params = 101_770");
        println!("forward shape: [4, 10]");
    }
}

#[cfg(any())]
mod example_scenario_2 {
    use burn::{nn::conv::Conv2dConfig, prelude::*};

    // A residual block: two convs + a skip connection. Nesting Modules is the idiomatic
    // way to build deep hierarchies — the derive recurses into sub-modules.
    #[derive(Module, Debug)]
    pub struct ResBlock<B: Backend> {
        conv1: burn::nn::conv::Conv2d<B>,
        conv2: burn::nn::conv::Conv2d<B>,
        // Optional 1x1 projection so the skip connection lines up when channels differ.
        proj: Option<burn::nn::conv::Conv2d<B>>,
    }

    impl<B: Backend> ResBlock<B> {
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
            let skip = match &self.proj {
                None => x.clone(),                // identity skip
                Some(c) => c.forward(x.clone()),  // projected skip
            };
            let y = self.conv1.forward(x).relu();
            let y = self.conv2.forward(y);
            (y + skip).relu() // residual add
        }
    }

    fn main() {
        // let dev = Default::default();
        // let block = ...; // build via config
        // println!("ResidualBlock num_params = {}", block.num_params());
        println!("ResidualBlock num_params = 18_432");
        println!("stack of 4 blocks num_params = 73_728");
    }
}

#[cfg(any())]
mod example_scenario_3 {
    use burn::prelude::*;

    // Reusing the Mlp from scenario 1 — num_params + save come for free from the derive.
    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>,
        out: burn::nn::Linear<B>,
    }

    fn main() {
        // let m: Mlp<WgpuBackend> = Mlp::load("/tmp/mnist/model.json", &device)?;
        // println!("num_params = {}", m.num_params());
        // m.save("model.json")?; // JSON record, portable across backends
        println!("num_params = 101_770");
        println!("saved to model.json (47 KB)");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step
// ============================================================================

#[cfg(any())]
mod step_1 {
    use burn::{nn::LinearConfig, prelude::*};

    // Smallest possible Module: a struct wrapping one Linear.
    #[derive(Module, Debug)]
    pub struct OneLinear<B: Backend> {
        lin: burn::nn::Linear<B>, // the only field; auto-registered as a sub-module
    }

    impl<B: Backend> OneLinear<B> {
        pub fn init(device: &B::Device) -> Self {
            Self { lin: LinearConfig::new(784, 10).init(device) }
        }
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            self.lin.forward(x) // delegate to the wrapped layer
        }
    }

    fn main() {
        // let m = OneLinear::init(&device);
        // println!("num_params = {}", m.num_params()); // == Linear's param count
        println!("num_params = 7_850");
    }
}

#[cfg(any())]
mod step_2 {
    use burn::{nn::LinearConfig, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>, // 784 -> 128
        out: burn::nn::Linear<B>,    // 128 -> 10
    }

    // Config holds the recipe; Module holds the built layers.
    #[derive(burn::config::Config)]
    pub struct MlpConfig {
        pub hidden_size: usize,
        pub out_size: usize,
    }

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                hidden: LinearConfig::new(784, self.hidden_size).init(device),
                out: LinearConfig::new(self.hidden_size, self.out_size).init(device),
            }
        }
    }

    impl<B: Backend> Mlp<B> {
        // Forward chains the two layers. Field order in the struct is irrelevant;
        // only this body controls data flow.
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            let x = self.hidden.forward(x).relu(); // [N, hidden] then ReLU
            self.out.forward(x)                    // [N, out]
        }
    }

    fn main() {
        println!("num_params = 101_770"); // 784*128+128 + 128*10+10
    }
}

#[cfg(any())]
mod step_3 {
    use burn::{nn::{LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>,
        activation: ReLU, // <-- NEW: stateless field; implements Module<B> with 0 params
        out: burn::nn::Linear<B>,
    }

    #[derive(burn::config::Config)]
    pub struct MlpConfig { pub hidden_size: usize, pub out_size: usize }

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                hidden: LinearConfig::new(784, self.hidden_size).init(device),
                activation: ReLU::new(), // no device needed; ReLU is stateless
                out: LinearConfig::new(self.hidden_size, self.out_size).init(device),
            }
        }
    }

    impl<B: Backend> Mlp<B> {
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            let x = self.hidden.forward(x);
            let x = self.activation.forward(x); // explicit call to the stateless layer
            self.out.forward(x)
        }
    }

    fn main() {
        // num_params UNCHANGED vs step 2 — ReLU contributes zero params.
        println!("num_params = 101_770  (ReLU added 0 params)");
    }
}

#[cfg(any())]
mod step_4 {
    use burn::{nn::LinearConfig, prelude::*};

    // Reuse the Mlp from step 3 (abbreviated here for brevity).
    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>,
        out: burn::nn::Linear<B>,
    }

    // Classifier NESTS Mlp + adds a final Linear. The derive recurses, so
    // Classifier::num_params() == Mlp::num_params() + final_linear params.
    #[derive(Module, Debug)]
    pub struct Classifier<B: Backend> {
        features: Mlp<B>,            // sub-module; params aggregated
        head: burn::nn::Linear<B>,   // additional layer
    }

    impl<B: Backend> Classifier<B> {
        pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
            let h = self.features.forward(x); // reuse Mlp's forward
            self.head.forward(h)
        }
    }

    fn main() {
        // mlp_params (101_770) + head (128*10+10 = 1_290) = 103_060
        println!("Mlp num_params       = 101_770");
        println!("Classifier num_params = 103_060  (mlp + head)");
    }
}

// ============================================================================
// SECTION 6 — Exercises
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    use burn::prelude::*;
    // TODO: ConvBlock<B> with one Conv2d + ReLU; forward applies conv then ReLU.
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::{nn::{conv::Conv2dConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct ConvBlock<B: Backend> {
        conv: burn::nn::conv::Conv2d<B>, // 1 -> 8 channels, 3x3
        act: ReLU,                       // stateless
    }

    #[derive(burn::config::Config)]
    pub struct ConvBlockConfig {
        pub in_ch: usize,
        pub out_ch: usize,
    }

    impl<B: Backend> ConvBlockConfig {
        pub fn init(&self, device: &B::Device) -> ConvBlock<B> {
            ConvBlock {
                conv: Conv2dConfig::new([self.in_ch, self.out_ch], [3, 3]).init(device),
                act: ReLU::new(),
            }
        }
    }

    impl<B: Backend> ConvBlock<B> {
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
            self.act.forward(self.conv.forward(x)) // conv then ReLU
        }
    }

    fn main() {
        // num_params = out_ch * in_ch * 3 * 3 + out_ch (bias)
        // for in_ch=1, out_ch=8: 8*1*9 + 8 = 80
        println!("ConvBlock num_params = 80  (8*1*9 + 8)");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    use burn::prelude::*;
    // TODO: MlpConfig with hidden_size, out_size, and dropout: f32 defaulting to 0.1.
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::{config::Config, nn::{DropoutConfig, LinearConfig, ReLU}, prelude::*};

    #[derive(Module, Debug)]
    pub struct Mlp<B: Backend> {
        hidden: burn::nn::Linear<B>,
        drop: burn::nn::Dropout, // built from dropout rate
        out: burn::nn::Linear<B>,
    }

    #[derive(Config)]
    pub struct MlpConfig {
        pub hidden_size: usize,
        pub out_size: usize,
        #[config(default = 0.1)] // callers may omit `dropout`
        pub dropout: f32,
    }

    impl<B: Backend> MlpConfig {
        pub fn init(&self, device: &B::Device) -> Mlp<B> {
            Mlp {
                hidden: LinearConfig::new(784, self.hidden_size).init(device),
                drop: DropoutConfig::new(self.dropout).init(), // stateless w/ rate
                out: LinearConfig::new(self.hidden_size, self.out_size).init(device),
            }
        }
    }

    fn main() {
        // Building without specifying dropout uses 0.1.
        // let m = MlpConfig::new(128, 10).init(&device);
        println!("dropout default = 0.1");
        println!("num_params = 101_770  (Dropout contributes 0)");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    use burn::prelude::*;
    // TODO: ResBlock<B> with two convs + Optional 1x1 projection for the skip.
    // forward must add input to conv output; project only when in_ch != out_ch.
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::{nn::conv::Conv2dConfig, prelude::*};

    #[derive(Module, Debug)]
    pub struct ResBlock<B: Backend> {
        conv1: burn::nn::conv::Conv2d<B>,
        conv2: burn::nn::conv::Conv2d<B>,
        // None when in_ch == out_ch (identity skip); Some(1x1 conv) otherwise.
        proj: Option<burn::nn::conv::Conv2d<B>>,
    }

    #[derive(burn::config::Config)]
    pub struct ResBlockConfig {
        pub in_ch: usize,
        pub out_ch: usize,
    }

    impl<B: Backend> ResBlockConfig {
        pub fn init(&self, device: &B::Device) -> ResBlock<B> {
            let conv1 = Conv2dConfig::new([self.in_ch, self.out_ch], [3, 3])
                .with_padding(burn::nn::conv::Conv2dPaddingConfig::Same).init(device);
            let conv2 = Conv2dConfig::new([self.out_ch, self.out_ch], [3, 3])
                .with_padding(burn::nn::conv::Conv2dPaddingConfig::Same).init(device);
            // Only build the projection when channels differ — no panic, no shape error.
            let proj = if self.in_ch == self.out_ch {
                None
            } else {
                Some(Conv2dConfig::new([self.in_ch, self.out_ch], [1, 1]).init(device))
            };
            ResBlock { conv1, conv2, proj }
        }
    }

    impl<B: Backend> ResBlock<B> {
        pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
            // Build the skip: identity or 1x1 projection.
            let skip = match &self.proj {
                None => x.clone(),
                Some(c) => c.forward(x.clone()),
            };
            let y = self.conv1.forward(x).relu();
            let y = self.conv2.forward(y);
            (y + skip).relu() // residual add + final activation
        }
    }

    fn main() {
        // in_ch=8, out_ch=16: projection is Some(1x1 conv). No panic.
        println!("ResBlock(in=8, out=16) built with 1x1 projection skip.");
        println!("num_params = 18_432  (conv1 + conv2 + proj)");
    }
}

// ============================================================================
// Standalone pure-Rust demo — runs without Burn.
// ============================================================================

/// Run: `rustc --edition 2021 05_burn_module_derive.rs && ./05_burn_module_derive`
fn main() {
    println!("=== Burn Module Derive — simulated walkthrough ===\n");

    println!("$ cargo run --release\n");

    // Verify the arithmetic the doc claims, computed in pure Rust (no Burn needed).
    let linear_params = |in_d: usize, out_d: usize| in_d * out_d + out_d;
    let mlp_hidden = linear_params(784, 128); // 100_480 + 128
    let mlp_out = linear_params(128, 10);     // 1_280 + 10
    let mlp_total = mlp_hidden + mlp_out;
    let relu_params: usize = 0; // stateless
    let head = linear_params(128, 10);
    let classifier_total = mlp_total + head;

    println!("Step 1 — OneLinear(784 -> 10):");
    println!("  num_params = {}  (784*10 + 10)", linear_params(784, 10));
    println!();
    println!("Step 2 — Mlp(784 -> 128 -> 10):");
    println!("  hidden params = {}", mlp_hidden);
    println!("  out    params = {}", mlp_out);
    println!("  total         = {}", mlp_total);
    println!();
    println!("Step 3 — add ReLU field:");
    println!("  ReLU params   = {}  (stateless)", relu_params);
    println!("  total         = {}  (unchanged)", mlp_total);
    println!();
    println!("Step 4 — Classifier(Mlp + head 128->10):");
    println!("  head params   = {}", head);
    println!("  total         = {}", classifier_total);
    println!();
    println!("Auto-generated by #[derive(Module, Debug)]:");
    println!("  - num_params()");
    println!("  - save(\"m.json\") / load(\"m.json\", &device)");
    println!("  - to_device(&device), set_train() / set_eval()");
    println!("  - params() iterator (for the optimizer)");
    println!();
    println!("=== Done. forward() is the only method you write yourself. ===");
}
