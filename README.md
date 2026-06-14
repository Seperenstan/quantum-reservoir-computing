# Quantum Reservoir Computing

Simulating quantum systems as **reservoirs** for machine learning — using the
natural dynamics of interacting qubits as a fixed, high-dimensional feature map
and training only a lightweight linear readout on top.

Quantum Reservoir Computing (QRC) sidesteps the hardest part of variational
quantum machine learning: instead of optimising the quantum circuit itself
(which runs into barren plateaus and vanishing gradients), the quantum dynamics
are left *fixed*. Classical data is injected into the system, the system evolves
and entangles, and we simply measure observables over time. Those measurements
form a rich, non-linear embedding that a plain linear model can classify. This
gradient-free recipe is well suited to noisy, near-term quantum hardware.

This repository implements QRC from scratch (NumPy + SciPy, no quantum-ML
framework) for two tasks:

1. **MNIST digit classification** with a chain of 8 Rydberg atoms.
2. **A temporal "timer" task** with a disordered transverse-field Ising model.

> Originally built as a lab project for the *Quantum Computation and Machine
> Learning* course at LMU Munich. The full assignment is included as
> [`lab_instructions.pdf`](lab_instructions.pdf).

---

## Task 1 — MNIST classification with Rydberg atoms

[`qrc_classification.ipynb`](qrc_classification.ipynb)

A chain of `N = 8` Rydberg atoms evolves under the Hamiltonian

$$H = \frac{\Omega}{2}\sum_i \sigma^x_i \;-\; \sum_i \Delta_i \hat n_i \;+\; \sum_{i<j}\frac{C}{|i-j|^6}\,\hat n_i \hat n_j$$

The pipeline:

1. **Encode.** Each MNIST image (28×28) is flattened, normalised, and reduced to
   **8 principal components** with PCA. PCA is purely linear, so any non-linearity
   in the final features can only come from the quantum dynamics.
2. **Inject.** The 8 PCA components are scaled to `[-6, 6]` and mapped onto the
   per-atom detunings $\Delta_i$ of the Hamiltonian.
3. **Evolve & measure.** The system is propagated with $U = e^{-iH\,\delta t}$ from
   $t=0$ to $t=4$ in steps of $\delta t = 0.5$. At each step we measure
   $\langle \sigma^z_i \rangle$ and the two-body correlations
   $\langle \sigma^z_i \sigma^z_j \rangle$. Stacked across time, these become the
   **quantum embedding**.
4. **Classify.** A linear (or small MLP) classifier is trained on the embeddings
   with cross-entropy + Adam.

### The key experiment: does the quantum interaction actually help?

The interaction term, controlled by `C`, is the only source of non-linearity. We
compare five setups (1000 train / 100 test images):

| # | Features | Classifier | Test accuracy |
|---|----------|-----------|:---:|
| 1 | Quantum embedding, **C = 0** (no interaction) | Linear | **0.50** |
| 2 | Quantum embedding, **C = 1e7** (interaction on) | Linear | **0.81** |
| 3 | Raw PCA features | Linear | 0.70 |
| 4 | Raw PCA features | 4-layer MLP | 0.82 |
| 5 | Quantum embedding, C = 1e7 | 4-layer MLP | 0.75 |

![Test accuracy across setups](figures/classification_comparison.png)

**Takeaway.** Turning the atom–atom interaction on lifts a *linear* classifier
from 50% → 81% (setups 1 → 2). With no interaction the reservoir is just a linear
map of the PCA inputs, so a linear readout can't beat the raw-PCA baseline. Switch
the interaction on and the linear readout becomes competitive with a 4-layer
neural network trained on the same data (0.81 vs 0.82) — the quantum dynamics are
doing the non-linear feature engineering for free.

## Task 2 — Timer task with a disordered Ising reservoir

[`qrc_timer_task.ipynb`](qrc_timer_task.ipynb)

A temporal memory task: a binary cue flips from 0 → 1 at time $k'$, and the
reservoir must "fire" a single spike exactly $\tau_\text{timer}$ steps later. The
reservoir is `N = 6` qubits under a fully connected, disordered transverse-field
Ising model,

$$H = \sum_{i<j} J_{ij}\,\sigma^x_i\sigma^x_j + h\sum_i \sigma^z_i,\qquad J_{ij}\sim\mathcal{U}[-0.5, 0.5]$$

Here the Hamiltonian is **fixed**; the input is injected by overwriting the first
qubit's state at each step (partial trace + re-tensoring via QuTiP). Each step is
split into `V` **virtual nodes** (temporal multiplexing) to expand the readout
feature vector, and a linear readout is fit with the Moore–Penrose pseudoinverse.

| With temporal multiplexing (V = 10) | Without (V = 1) |
|---|---|
| ![Timer task, V=10](figures/timer_V10.png) | ![Timer task, V=1](figures/timer_V1.png) |

With `V = 10` virtual nodes the reservoir reproduces the delayed spike almost
perfectly across delays of 5–25 steps; collapsing to `V = 1` destroys the
memory, showing how much temporal multiplexing contributes to the reservoir's
effective short-term memory.

---

## Running it

```bash
pip install -r requirements.txt
jupyter notebook   # open either notebook and run top-to-bottom
```

MNIST is downloaded automatically by `torchvision` into `./data` on first run.
The notebooks ship with their outputs (figures + metrics) so you can read the
results without re-running; the linear-classifier experiments train for 40k
epochs and take a couple of minutes each on CPU.

## What's here

```
qrc_classification.ipynb   Task 1 — Rydberg-atom MNIST classification
qrc_timer_task.ipynb       Task 2 — disordered Ising timer task
lab_instructions.pdf       Original course assignment
figures/                   Result figures used in this README
requirements.txt
```

## Implementation notes

- Everything is built from 2×2 Pauli matrices lifted to the full $2^N$-dim
  Hilbert space with Kronecker products (`extend_single_qubit_operator` /
  `extend_two_qubit_operator`) — no quantum-circuit library, so the mechanics
  stay transparent.
- Task 1 evolves a pure state vector ($U|\psi\rangle$); Task 2 evolves a density
  matrix ($U\rho U^\dagger$) because injecting a fresh input qubit each step
  requires tracing out and re-tensoring, which only makes sense for mixed states.
- The reservoir is never trained — only the final linear readout is. That's the
  whole point of reservoir computing.
