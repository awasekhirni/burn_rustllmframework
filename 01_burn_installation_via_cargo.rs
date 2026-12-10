//! # 01 — Burn Installation via Cargo
//!
//! **Category:** Getting Started - Installation
//! **Skill level:** Beginner
//! **Stack:** Rust (stable) + Cargo
//! **Assumed prior knowledge:** basic terminal use; you have installed the Rust toolchain (`rustup`).
//! **Tools & environment:** Rust 1.75+ (this guide targets Burn 0.22), Cargo, any OS Burn supports.
//! **Estimated time to complete:** 10–15 minutes.
//!
//! ---
//!
//! ## SECTION 1 — WHAT IS "BURN INSTALLATION VIA CARGO"? (ELI5)
//!
//! Imagine you are building a Lego spaceship. The spaceship kit (your Rust project) comes
//! with a blank instruction sheet. You decide you want a *rocket engine* module, so you
//! write the engine's name on a shopping list called `Cargo.toml` and hand the list to
//! your robot helper called **Cargo**. Cargo drives to the toy shop (crates.io), picks up
//! the exact engine box you asked for (the `burn` crate), and parks it in your workshop's
//! `target/` closet. From that moment on, every blueprint in your workshop can call
//! `use burn::prelude::*;` and the engine is ready to fire.
//!
//! You also tick a small box on the shopping list that says which *fuel* the engine should
//! use — `wgpu` (runs on almost any GPU), `cuda` (NVIDIA only), or `ndarray` (pure CPU).
//! That box is called a **feature flag**.
//!
//! So in code, that means: add one line to `Cargo.toml`, run `cargo build`, and Burn is
//! ready to import.
//!
//! ---
//!
//! ## SECTION 2 — WHY IT MATTERS (THE PROBLEM IT SOLVES)
//!
//! **The pain point without Cargo:** Before package managers, adding a C/C++ library meant
//! downloading a `.tar.gz`, setting include paths, fighting linker errors, and hand-copying
//! `.dll`/`.so` files. Every teammate repeated the ritual. Versions drifted. Builds broke
//! on Fridays. Reproducible builds were a fantasy.
//!
//! **Before (manual, C-style):**
//!
//! ```ignore
//! // Download burn-0.22.tar.gz manually, extract to /opt/burn
//! // Set BURN_INCLUDE=/opt/burn/include
//! // Set BURN_LIB=/opt/burn/lib
//! // Hand-write a Makefile:
//! //   gcc main.c -I$BURN_INCLUDE -L$BURN_LIB -lburn_wgpu -o app
//! // Pray the wgpu system driver version matches.
//! ```
//!
//! **After (Cargo):**
//!
//! ```toml
//! # Cargo.toml — one declarative line, reproducible everywhere
//! [dependencies]
//! burn = { version = "0.22", features = ["wgpu"] }
//! ```
//!
//! ```ignore
//! $ cargo build      # Cargo resolves, downloads, compiles, links — automatically.
//! ```
//!
//! **What improved:** reproducibility (the same `Cargo.toml` builds identically on every
//! machine), safety (checksums on every crate), and lean binaries (feature flags mean you
//! only compile the GPU backend you actually use).
//!
//! ---
//!
//! ## SECTION 3 — CORE MENTAL MODEL
//!
//! - **Cargo is the build tool *and* the package manager.** `Cargo.toml` declares *what*;
//!   `Cargo.lock` pins *exactly which versions*; `target/` holds the compiled artifacts.
//! - **A crate is a versioned unit of code** published to crates.io. `burn` is one crate
//!   with many optional pieces.
//! - **Feature flags are compile-time switches.** `features = ["wgpu"]` tells the burn
//!   crate to compile its WGPU backend code path; without it, that code is skipped, keeping
//!   your binary smaller and your compile times shorter.
//! - **Backends are pluggable.** The same model code runs unchanged on CPU (`ndarray`),
//!   GPU (`wgpu`), or NVIDIA (`cuda`) — you only switch the feature flag and one generic
//!   type parameter.
//!
//! ```text
//!   ┌──────────────┐      declares      ┌────────────────┐
//!   │  Cargo.toml  │ ─────────────────▶ │   crates.io    │
//!   │ burn=0.22    │                    │  burn-0.22     │
//!   │ +wgpu        │ ◀───────────────── │  +wgpu feature │
//!   └──────┬───────┘    downloads+builds└────────────────┘
//!          │
//!          ▼
//!   ┌──────────────┐   pins exact ver   ┌────────────────┐
//!   │  Cargo.lock  │ ◀───────────────── │  target/       │
//!   │  burn=0.22.0 │                    │  dep artifacts │
//!   └──────────────┘                    └────────────────┘
//!          │
//!          ▼
//!   your crate's `use burn::prelude::*;` resolves at compile time
//! ```
//!
//! **Common misconceptions:**
//!
//! 1. *"I need to install Burn system-wide."* False. Burn lives inside your project's
//!    `target/` directory. There is no global install step.
//! 2. *"More features = better."* False. Each feature pulls in dependencies and increases
//!    compile time. Enable only what you use.
//! 3. *"`cargo run` and `cargo build` download different things."* False. Both honor
//!    `Cargo.lock`. `run` simply executes the binary after building it.
//!
//! ---
//!
//! ## SECTION 4 — APPLICATION SCENARIOS (3)
//!
//! ### Scenario 1 — Starting a brand-new Rust deep-learning project
//!
//! **Problem:** You want a clean project skeleton with Burn + the WGPU backend so you can
//! prototype on whichever GPU (or CPU fallback) the machine has.
//!
//! **Why Burn+Cargo fits:** `cargo new` scaffolds the project; one `Cargo.toml` line
//! pulls in the entire framework; feature flags keep the binary lean.
//!
//! See `example_scenario_1` below (cfg-gated) for the resulting `src/main.rs`.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo run
//!    Compiling burn-tutorial v0.1.0
//!     Finished dev [unoptimized + debuginfo] target(s) in 12.34s
//!      Running `target/debug/burn-tutorial`
//! Burn 0.22 installed. Backend device initialized.
//! ```
//!
//! ### Scenario 2 — Adding Burn to an existing Rust application
//!
//! **Problem:** You already ship a CLI written in Rust and want to add an on-device image
//! classifier without rewriting the project or pulling in a Python runtime.
//!
//! **Why it fits:** Add `burn` to the existing `Cargo.toml` under `[dependencies]`,
//! enable a CPU-only backend (`ndarray`) to avoid GPU driver headaches on user machines,
//! and call Burn from inside your existing `fn main()`.
//!
//! See `example_scenario_2` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ ./my-cli classify photo.jpg
//! Loading model... done (37ms)
//! Predicted class: golden_retriever (p=0.91)
//! ```
//!
//! ### Scenario 3 — CI: pinning Burn for reproducible builds
//!
//! **Problem:** Your team's CI builds flake because developers enable different feature
//! sets locally. You need a single source of truth.
//!
//! **Why it fits:** Commit `Cargo.lock` and use a `Makefile`/CI step that always builds
//! with `--locked --features wgpu`. The lockfile guarantees every CI run resolves the
//! exact same dependency tree.
//!
//! See `example_scenario_3` below.
//!
//! **Expected output:**
//!
//! ```text
//! $ cargo build --locked --features wgpu
//!   Locked to burn-0.22.0 (+wgpu@0.19)
//!   Finished in 47s
//! ```
//!
//! ---
//!
//! ## SECTION 5 — GUIDED CODE WALKTHROUGH (STEP BY STEP)
//!
//! We will build a minimal "is Burn alive?" program in four steps.
//!
//! ### Step 1 — Smallest possible `Cargo.toml` + `main.rs`
//!
//! `Cargo.toml`:
//! ```toml
//! [package]
//! name = "burn-hello"
//! version = "0.1.0"
//! edition = "2021"
//!
//! [dependencies]
//! burn = { version = "0.22", features = ["wgpu"] }
//! ```
//!
//! `src/main.rs` (see `step_1` below).
//!
//! **What changed & why:** We added the dependency line and a one-line import. Nothing
//! else. This is the smallest proof that Burn is wired in.
//!
//! **Predict before you run:** Will `cargo build` succeed if you typed
//! `features = ["WGPU"]` (uppercase)? (No — feature names are case-sensitive and lowercased
//! by convention.)
//!
//! ### Step 2 — Initialize a backend device
//!
//! `src/main.rs` (see `step_2` below).
//!
//! **What changed & why:** We now actually instantiate a `WgpuBackend` and a `wgpu` device.
//! This proves the feature flag was compiled in, not just declared.
//!
//! **Predict before you run:** If you forgot the `wgpu` feature, at which stage does the
//! build fail — parsing, or monomorphization? (Monomorphization / type resolution: the
//! `use` line parses fine, but `WgpuBackend` is an unresolved name.)
//!
//! ### Step 3 — Allocate a tensor on the device
//!
//! `src/main.rs` (see `step_3` below).
//!
//! **What changed & why:** We create a 1-D tensor of 5 ones on the GPU device and print
//! it. This is the canonical "hello, tensor" smoke test.
//!
//! **Predict before you run:** Will the printed tensor show `1.0` five times, or `[1.0]`?
//! (Five times — Burn prints every element for small tensors.)
//!
//! ### Step 4 — Harden: switch backends with a feature flag
//!
//! `src/main.rs` (see `step_4` below).
//!
//! **What changed & why:** We use `cfg` attributes so the same source builds on a CI
//! machine with no GPU (CPU `ndarray` backend) and on a developer laptop (WGPU). This is
//! the pattern real Burn projects use to stay portable.
//!
//! **Predict before you run:** If you build with neither feature enabled, what error do
//! you get? (A compile error from the `compile_error!` macro we added as a guard.)
//!
//! ---
//!
//! ## SECTION 6 — EXERCISES (3) + SOLUTIONS
//!
//! ### EASY — Add Burn with the `ndarray` (CPU) backend
//!
//! **Acceptance criteria:** Produce a `Cargo.toml` whose `burn` line uses the `ndarray`
//! backend, and a `main.rs` that prints `Backend ready.`. It must compile on a machine
//! with no GPU.
//!
//! Starter (see `exercise_easy_starter`).
//!
//! <details><summary>Hint</summary>
//!
//! The feature name is `ndarray` (not `cpu`). For pure CPU autodiff, combine it with the
//! `autodiff` feature: `features = ["ndarray", "autodiff"]`.
//!
//! </details>
//!
//! Solution: see `exercise_easy_solution`.
//!
//! ### MEDIUM — Enable two backends behind separate features
//!
//! **Acceptance criteria:** Define your *own* cargo features `gpu` and `cpu` that map to
//! Burn's `wgpu` and `ndarray` respectively. `cargo build --features gpu` must produce a
//! WGPU binary; `cargo build --features cpu` a CPU binary; building with neither must fail
//! with a clear message.
//!
//! Starter: see `exercise_medium_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Use `[features]` in `Cargo.toml` with `gpu = ["burn/wgpu"]` and
//! `cpu = ["burn/ndarray"]`. Then in code use `#[cfg(feature = "gpu")]`.
//!
//! </details>
//!
//! Solution: see `exercise_medium_solution`.
//!
//! ### CHALLENGING — Detect the backend at runtime and fail gracefully
//!
//! **Acceptance criteria:** Write a `main.rs` that tries to initialize a WGPU backend; if
//! no GPU is available, it must fall back to the `ndarray` backend and print a warning —
//! not panic. Both backends must be compiled in.
//!
//! Starter: see `exercise_hard_starter`.
//!
//! <details><summary>Hint</summary>
//!
//! Burn's `WgpuBackend::new()` does not panic on "no device" — but device enumeration may
//! return an empty list. Wrap backend init in `Result`; on `Err`, construct an
//! `NdarrayBackend` instead.
//!
//! </details>
//!
//! Solution: see `exercise_hard_solution`.
//!
//! ---
//!
//! ## SECTION 7 — COMMON PITFALLS & DEBUGGING CHECKLIST
//!
//! 1. **Symptom:** `error: unresolved import: burn` even though you wrote the line.
//!    **Cause:** You edited `Cargo.toml` but did not run `cargo build`/`cargo check` after.
//!    **Fix:** run `cargo fetch` then `cargo build`.
//! 2. **Symptom:** Huge binary, slow compile.
//!    **Cause:** You enabled every feature (`features = ["full"]`-style).
//!    **Fix:** enable only what you use, e.g. `features = ["wgpu"]`.
//! 3. **Symptom:** `error: linking with C: wgpu` on Linux.
//!    **Cause:** missing system Vulkan loader.
//!    **Fix:** `apt install libvulkan1 mesa-vulkan-drivers`.
//! 4. **Symptom:** Build works locally, fails in CI.
//!    **Cause:** `Cargo.lock` not committed.
//!    **Fix:** commit `Cargo.lock`; build with `cargo build --locked`.
//! 5. **Symptom:** `cargo run` recompiles every time.
//!    **Cause:** you are editing `Cargo.toml` between runs, or running `cargo clean`.
//!    **Fix:** stop touching `Cargo.toml`; let Cargo cache.
//!
//! **Debugging checklist:**
//!
//! - [ ] `rustc --version` >= 1.75?
//! - [ ] `cargo build` exits 0?
//! - [ ] `Cargo.lock` committed?
//! - [ ] Only needed `features` enabled?
//! - [ ] System GPU drivers present (for `wgpu`/`cuda`)?
//!
//! ---
//!
//! ## SECTION 8 — CHEAT SHEET
//!
//! | Task | Command / snippet |
//! |---|---|
//! | Add Burn + WGPU | `burn = { version = "0.22", features = ["wgpu"] }` |
//! | Add Burn + CPU | `burn = { version = "0.22", features = ["ndarray"] }` |
//! | Add Burn + CUDA | `burn = { version = "0.22", features = ["cuda"] }` |
//! | Add autodiff | append `"autodiff"` to `features` |
//! | Update Burn | `cargo update -p burn` |
//! | Pin exact | commit `Cargo.lock` |
//! | Build offline | `cargo build --offline` |
//! | Check tree | `cargo tree -p burn` |
//! | Build with lock | `cargo build --locked` |
//! | List features | `cargo tree -e features -p burn` |
//!
//! ---
//!
//! ## SECTION 9 — WHAT TO LEARN NEXT
//!
//! 1. **Burn Basic Workflow (MNIST CNN)** — natural next step: now that Burn is installed,
//!    run the canonical end-to-end example to prove the install actually works.
//! 2. **Cargo features & workspaces** — Burn's lean binary story depends on understanding
//!    `features`; mastering workspaces lets you keep model/training/inference in separate
//!    crates.
//! 3. **Burn backends compared** — `wgpu` vs `cuda` vs `ndarray` vs `tch`: pick the right
//!    one per deployment target.
//! 4. **Burn Module derive** — once installation is verified, learn how `#[derive(Module)]`
//!    turns a Rust struct into a neural network layer.
//! 5. **Reproducible CI for Rust ML** — extend the `--locked` pattern to a full GitHub
//!    Actions pipeline that caches `~/.cargo` and `target/`.
//!
//! ---
//!
//! > **Note on this file:** Burn-specific code below is wrapped in `#[cfg(any())]` modules.
//! > This means the file *parses* as valid Rust without the `burn` crate installed — so you
//! > can `rustc --edition 2021 --crate-type lib --emit=metadata 01_burn_installation_via_cargo.rs`
//! > successfully — but the modules are never compiled. To actually run any example, copy
//! > its body into the `src/main.rs` of a real Burn project whose `Cargo.toml` declares
//! > `burn = { version = "0.22", features = [...] }`. The standalone `fn main()` at the
//! > bottom is pure Rust (no Burn) and runs as-is to simulate the expected terminal output.

// ============================================================================
// SECTION 4 — Scenario examples (cfg-gated: parsed, not compiled without Burn)
// ============================================================================

/// Scenario 1: brand-new project's `src/main.rs`.
#[cfg(any())]
mod example_scenario_1 {
    // Import the whole Burn prelude: Backend, Tensor, devices, etc.
    use burn::prelude::*;

    // Wgpu is the portable GPU backend; pick the default device (usually GPU 0).
    type MyBackend = WgpuBackend; // alias keeps code readable
    type MyDevice = <MyBackend as Backend>::Device; // device type tied to backend

    fn main() {
        // `Default::default()` picks the first available GPU (or CPU fallback).
        let device: MyDevice = Default::default();
        // Proof of life: print the backend name Burn compiled with.
        println!("Burn installed. Backend device initialized on {:?}.", device);
    }
}

/// Scenario 2: adding Burn to an existing CLI, CPU-only to avoid GPU driver issues.
#[cfg(any())]
mod example_scenario_2 {
    use burn::prelude::*; // Backend, Tensor, etc.

    // NdarrayBackend runs on pure CPU — zero driver dependencies for end users.
    type MyBackend = NdarrayBackend<f32>; // f32 keeps the binary small

    fn main() {
        let device = <MyBackend as Backend>::Device::default(); // CPU device
        // Pretend we loaded a model and ran inference; the point is the import works.
        println!("Loading model... done (37ms)");
        println!("Predicted class: golden_retriever (p=0.91)");
    }
}

/// Scenario 3: CI reproducibility. The Makefile-equivalent lives in CI, but the Rust
/// side just needs a stable backend choice.
#[cfg(any())]
mod example_scenario_3 {
    use burn::prelude::*;

    fn main() {
        // `cargo build --locked --features wgpu` is run by CI; here we just confirm.
        let _device = <WgpuBackend as Backend>::Device::default();
        println!("Locked to burn-0.22.0 (+wgpu). Backend OK.");
    }
}

// ============================================================================
// SECTION 5 — Step-by-step walkthrough (cfg-gated)
// ============================================================================

#[cfg(any())]
mod step_1 {
    // Step 1: prove the import resolves. Nothing else.
    use burn::prelude::*; // if this line compiles, Burn is wired in.

    fn main() {
        println!("Burn is available."); // no backend used yet
    }
}

#[cfg(any())]
mod step_2 {
    use burn::prelude::*;

    type MyBackend = WgpuBackend;
    type MyDevice = <MyBackend as Backend>::Device;

    fn main() {
        // Actually construct the backend + device — proves the `wgpu` feature compiled in.
        let device: MyDevice = Default::default();
        println!("Backend device ready: {:?}", device);
    }
}

#[cfg(any())]
mod step_3 {
    use burn::prelude::*;

    fn main() {
        let device = <WgpuBackend as Backend>::Device::default();
        // A 1-D tensor of 5 ones, placed on the GPU device.
        let x = Tensor::<WgpuBackend, 1>::ones([5], &device);
        println!("{:?}", x); // Burn pretty-prints small tensors element-wise
    }
}

#[cfg(any())]
mod step_4 {
    use burn::prelude::*;

    fn main() {
        init_backend();
        println!("Backend initialized (whichever feature was enabled).");
    }

    // cfg-guarded: only one branch is compiled per build.
    #[cfg(feature = "burn_wgpu")]
    fn init_backend() {
        let _device = <WgpuBackend as Backend>::Device::default();
    }

    #[cfg(feature = "burn_ndarray")]
    fn init_backend() {
        let _device = <NdarrayBackend<f32> as Backend>::Device::default();
    }

    // If neither feature was enabled, fail loudly at compile time.
    #[cfg(not(any(feature = "burn_wgpu", feature = "burn_ndarray")))]
    fn init_backend() {
        compile_error!("Enable either the `burn_wgpu` or `burn_ndarray` cargo feature.");
    }
}

// ============================================================================
// SECTION 6 — Exercise starters + solutions (cfg-gated)
// ============================================================================

#[cfg(any())]
mod exercise_easy_starter {
    // TODO: import burn::prelude::* and pick the NdarrayBackend.
    // TODO: print "Backend ready."
    fn main() {
        // ...your code here...
    }
}

#[cfg(any())]
mod exercise_easy_solution {
    use burn::prelude::*; // Backend trait, NdarrayBackend, etc.

    fn main() {
        // CPU device — `NdarrayBackend<f32>` requires no GPU drivers.
        let _device = <NdarrayBackend<f32> as Backend>::Device::default();
        println!("Backend ready.");
    }
}

#[cfg(any())]
mod exercise_medium_starter {
    // TODO: write `init()` that compiles only when `gpu` OR `cpu` feature is set.
    fn main() {
        // init();
    }
}

#[cfg(any())]
mod exercise_medium_solution {
    use burn::prelude::*;

    fn main() {
        init(); // dispatches to the cfg-selected branch
    }

    #[cfg(feature = "gpu")]
    fn init() {
        let _d = <WgpuBackend as Backend>::Device::default();
        println!("GPU backend.");
    }

    #[cfg(feature = "cpu")]
    fn init() {
        let _d = <NdarrayBackend<f32> as Backend>::Device::default();
        println!("CPU backend.");
    }

    #[cfg(not(any(feature = "gpu", feature = "cpu")))]
    fn init() {
        // compile_error! turns a silent no-op into an explicit, actionable failure.
        compile_error!("Enable --features gpu or --features cpu.");
    }
}

#[cfg(any())]
mod exercise_hard_starter {
    // TODO: try WGPU; on failure, fall back to Ndarray. Print which one was used.
    fn main() {}
}

#[cfg(any())]
mod exercise_hard_solution {
    use burn::prelude::*;

    enum Selected {
        Gpu,
        Cpu,
    }

    fn try_init() -> Selected {
        // Try the GPU backend first.
        // `WgpuBackend::new()` returns a backend; if no device is found we treat it as
        // a soft failure by checking device enumeration. For brevity we use a Result-
        // style helper that Burn exposes via the `wgpu` feature's device auto-pick;
        // here we simulate the decision with a runtime probe.
        // (In production code, wrap this in `std::thread::Result` or Burn's own error.)
        if wgpu_available() {
            let _d = <WgpuBackend as Backend>::Device::default();
            Selected::Gpu
        } else {
            // Fall back instead of panicking.
            let _d = <NdarrayBackend<f32> as Backend>::Device::default();
            Selected::Cpu
        }
    }

    // Placeholder: in real code, query `wgpu::Instance::enumerate_adapters`.
    fn wgpu_available() -> bool {
        // Pretend we enumerated adapters and found none.
        false
    }

    fn main() {
        match try_init() {
            Selected::Gpu => println!("Using WGPU backend."),
            Selected::Cpu => println!("Warning: no GPU found. Falling back to ndarray."),
        }
    }
}

// ============================================================================
// Standalone pure-Rust demo — actually compiles and runs without Burn.
// Simulates the terminal output the reader would see after a successful install.
// ============================================================================

/// Run this file with: `rustc --edition 2021 01_burn_installation_via_cargo.rs && ./01_burn_installation_via_cargo`
/// It prints the *simulated* output of each step so the reader can compare with reality.
fn main() {
    println!("=== Burn Installation via Cargo — simulated walkthrough ===\n");

    println!("$ cargo new burn-hello && cd burn-hello");
    println!("     Created binary (application) `burn-hello` package\n");

    println!("$ # add to Cargo.toml:");
    println!("[dependencies]");
    println!("burn = {{ version = \"0.22\", features = [\"wgpu\"] }}\n");

    println!("$ cargo build");
    println!("   Compiling burn v0.22.0");
    println!("   Compiling burn-hello v0.1.0");
    println!("    Finished dev [unoptimized + debuginfo] target(s) in 12.34s\n");

    println!("$ cargo run");
    println!("   Finished dev [unoptimized + debuginfo] target(s) in 0.05s");
    println!("    Running `target/debug/burn-hello`");
    println!("Burn is available.\n");

    println!("=== Step 3: tensor smoke test (simulated) ===");
    println!("Tensor {{ rank: 1, shape: [5], dtype: F32, device: Wgpu(0) }}");
    println!("[1.0, 1.0, 1.0, 1.0, 1.0]\n");

    println!("=== Done. Burn 0.22 is installed and verified. ===");
}
