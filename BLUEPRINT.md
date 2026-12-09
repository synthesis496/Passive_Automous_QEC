# Architectural Blueprint: Fibonacci Fractal Time & Dual-Rail Mirror QEC (v2.0)

**Inventor:** Chutiphong Bunloed (Buriram, Thailand)  
**Core Philosophy:** *"Errors are not corrected. They are structurally absent."*

---

## 1. Theoretical Foundations & Five Pillars

### Pillar I: Fibonacci Fractal Clock (Quasi-Periodic Time Grid)
Instead of linear, periodic time evolution (which allows error resonances to accumulate), the system evolves along a Sturmian substitution grid (`A -> AB`, `B -> A`) governed by the golden ratio `φ = (1 + √5) / 2`:

* **Step Intervals:** `Δτ_k = t_0 · φ^(w_k - 1)`, where `w_k = ⌊(k + 2)φ⌋ - ⌊(k + 1)φ⌋`
* **Impulse & Smooth Envelopes:**
  ```text
  T_Fib(t) = Σ exp( - (t - F_n · t_0)² / σ² )
  ```
* **Symmetric & Folded Modulation:**
  ```text
  T_Fib_sym(t)  = T_Fib(t) + T_Fib(-t)
  T_Fib_fold(t) = T_Fib( {t · φ} )
  ```
* **No-Resonance Principle:** Because the spectral density `ρ_Fib(ω)` is quasi-periodic and irrational, periodic noise accumulation and heating resonances are structurally suppressed.

---

### Pillar II: Antisymmetric Mirror Involution (`M`)
The state space is governed by a mirror involution operator `M` (`M² = I`) reversing basis order (`|k⟩ ↔ |d - 1 - k⟩`):

* **Parity-Protected Core Projector:** `P = |1⟩⟨1| + |3⟩⟨3|` (Odd-Parity Logical Subspace).
* **Structural Cancellation Condition:**
  ```text
  T_Fib(t) · (1 + M)|Ψ⟩ = 0   and   ∫ [S(x) + M·S(x)] dx = 0
  ```
  Errors that break mirror-parity symmetry are forced to cancel out identically.

---

### Pillar III: Nonlinear Limit Cycle vs. Static Dark States
Rather than trapping quantum information in fragile static dark states (`L|ψ⟩ = 0`), this architecture steers open-system trajectories into a **symmetry-protected Limit Cycle** (`T^n(z) -> Limit Cycle` with `ΔQ = 0` thermodynamic steady state). This provides autonomous self-healing against multi-channel noise without measurement overhead.

---

### Pillar IV: Dual-Rail DNA Helical Flow & `U_Fold` (v2.0 Extension)
To interface with external active QEC architectures (e.g., Surface Codes), the prototype scales from a single 5-level node to **two counter-propagating rails** (`H_AB = H_A ⊗ H_B`):

* **Rail A (Logical Interface Bus):** Directly interfaces with external quantum processors/channels.
* **Rail B (Mirror Shadow Rail):** Counter-propagates (`H_helical = H_A ⊗ I - I ⊗ H_B`) and reflects symmetry back into Rail A via the folding tensor:
  ```text
  U_Fold = Σ |k⟩⟨k| ⊗ |d - 1 - k⟩⟨d - 1 - k|
  ```
* **Anti-Cascade Conservation Law:**
  ```text
  lim (n -> ∞)  T_Fib(τ_n) · || (I + M ⊗ M) ρ_AB(τ_n) || = 0
  ```

---

### Pillar V: Lattice Extension Roadmap (`D16+` / `SO(32)`)
* **Phase 1 (`v1.2` - Completed):** Single 5-level qudit prototype demonstrating `99.6%` odd-parity core retention and `2.68×` composite-noise survival gain.
* **Phase 2 (`v2.0` - Active in `dev-dual-rail`):** 25D Dual-Rail Helical Bus (`5 × 5`) acting as a **Measurement-Free Leakage Pre-Filter** for active QEC decoders.
* **Phase 3 (Future):** Scaling dual rails to 8-qubit counter-propagating chains forming an Even Unimodular Lattice (`D16+`) with infinite fractal extension `|Ψ_∞⟩`.

---

## 2. Development Checklist (`dev-dual-rail` -> `v2.0.0`)
- [x] Implement `fermison_dual_rail.py` (25D Hilbert space, `U_Fold`, `M_cross`, `export_clean_rail_a`).
- [ ] Run `scripts/test_dual_rail_interface.py` comparing Single-Rail vs. Dual-Rail leakage suppression and fidelity on Rail A.
- [ ] Verify Anti-Cascade residual decay under asymmetric hardware noise.
- [ ] Add unit tests in `tests/test_dual_rail.py` and merge to `main` for `v2.0.0` release.
