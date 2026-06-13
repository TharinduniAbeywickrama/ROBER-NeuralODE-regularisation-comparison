# Neural ODE Regularisation Experiments for the ROBER Stiff System in Julia

This project implements Neural Ordinary Differential Equation (Neural ODE) experiments for learning the dynamics of the ROBER, also known as the Robertson, stiff chemical kinetics system using the Julia SciML ecosystem.

The project contains two related experiments:

* `compare_rober.jl` compares a baseline Neural ODE with a Neural ODE using both Jacobian regularisation and kinetic regularisation.
* `compare_rober_jonly.jl` compares a baseline Neural ODE with a Neural ODE using Jacobian regularisation only.

Both files belong to the same ROBER experiment project. The aim is to compare whether regularisation improves the accuracy, smoothness, and solver behaviour of a Neural ODE when learning a stiff dynamical system.

## 🚀 Overview

* Generate reference data by solving the true ROBER stiff ODE system
* Train a baseline Neural ODE to learn the system dynamics
* Train a regularised Neural ODE with Jacobian and kinetic regularisation
* Train a separate Jacobian-only regularised Neural ODE
* Compare prediction accuracy, training behaviour, solver cost, and regularity metrics
* Save plots, checkpoints, and numerical results for later analysis

## 🧪 The ROBER Stiff System

The true ROBER system is:

$$
\frac{dy_1}{dt} = -k_1 y_1 + k_3 y_2 y_3
$$

$$
\frac{dy_2}{dt} = k_1 y_1 - k_3 y_2 y_3 - k_2 y_2^2
$$

$$
\frac{dy_3}{dt} = k_2 y_2^2
$$

where:

* $y_1$, $y_2$, and $y_3$ are the chemical species concentrations
* $k_1$, $k_2$, and $k_3$ are reaction-rate parameters

In this experiment, the parameters are:

$$
k_1 = 0.04
$$

$$
k_2 = 3 \times 10^7
$$

$$
k_3 = 1 \times 10^4
$$

The initial condition is:

$$
u_0 = [1.0, 0.0, 0.0]
$$

The time interval is:

$$
t \in [0, 10^5]
$$

The ROBER system is useful for this experiment because it is stiff. This means the system contains dynamics that evolve on very different time scales. Some components change very quickly, while others change slowly. This makes it a challenging test case for Neural ODE training and ODE solver behaviour.

## 🧠 What is happening?

The true ROBER system is first solved using an ODE solver to generate reference data. Then a neural network is trained to learn the vector field of the system.

Instead of directly using the known ROBER equations, the Neural ODE learns a function of the form:

$$
\frac{d[y_1, y_2, y_3]}{dt}
=
\text{NeuralNetwork}([y_1, y_2, y_3])
$$

The learned neural network is embedded inside an ODE solver. The solver integrates the learned derivative function and produces predicted trajectories for $y_1$, $y_2$, and $y_3$.

The models are trained by minimizing the difference between:

* the reference ROBER trajectory
* the Neural ODE predicted trajectory

## 📁 Project Files

### `compare_rober.jl`

This script compares:

* baseline Neural ODE
* regularised Neural ODE with Jacobian regularisation and Kinetic regularisation

The regularised loss has the form:

$$
L_{\text{total}}
=
L_{\text{data}}
+
\lambda_J R_J
+
\lambda_K R_K
$$

In this file:

$$
\lambda_J = 10^{-5}
$$

$$
\lambda_K = 10^{-5}
$$

The output folders are:

* `results/baseline/`
* `results/regularized/`
* `figs/baseline/`
* `figs/regularized/`
* `figs/comparison/`

### `compare_rober_jonly.jl`

This script compares:

* baseline Neural ODE
* regularised Neural ODE with Jacobian regularisation only

The regularised loss has the form:

$$
L_{\text{total}}
=
L_{\text{data}}
+
\lambda_J R_J
$$

In this file:

$$
\lambda_J = 10^{-5}
$$

$$
\lambda_K = 0
$$

The output folders are:

* `results/baseline_jonly/`
* `results/regularized_jonly/`
* `figs/baseline_jonly/`
* `figs/regularized_jonly/`
* `figs/comparison_jonly/`

This script also saves:

* `results/summary_jonly.txt`

## 🔧 Regularisation Methods

### Jacobian Regularisation

Jacobian regularisation penalises high sensitivity of the learned vector field with respect to the state variables.

$$
R_J
=
\text{mean}
\left\|
\frac{\partial NN(y, \theta)}{\partial y}
\right\|_F^2
$$

where:

* $NN(y, \theta)$ is the neural network vector field
* $y = [y_1, y_2, y_3]$
* $\theta$ represents the neural network parameters
* $\|\cdot\|_F$ is the Frobenius norm

This encourages the learned dynamics to be smoother and less sensitive to small changes in the input state.

### Kinetic Regularisation

Kinetic regularisation penalises very large vector-field magnitudes.

$$
R_K
=
\text{mean}
\left\|
NN(y(t), \theta)
\right\|^2
$$

This encourages the Neural ODE to avoid overly aggressive derivatives and helps produce smoother learned trajectories.

## ⚙️ Model and Training Setup

The Neural ODE uses a feedforward neural network with:

* input dimension: 3
* output dimension: 3
* hidden width: 5
* activation function: GELU
* optimizer: ADAMW
* learning rate: 0.005
* maximum epoch budget: 50000
* early stopping patience: 500
* warmup epochs: 500
* number of saved time points: 50

The ODE solver used is:

```julia
AutoTsit5(Rosenbrock23(autodiff=false))
```

This is useful because the ROBER system is stiff, and the solver can switch to a stiff solver when needed.

## 📊 Metrics Used

The experiments compare the models using:

* total loss
* data loss
* mean absolute error
* mean squared error
* gradient norm
* Jacobian regularisation value
* kinetic regularisation value
* solver function evaluations
* solver accepted and rejected steps
* solver step count
* training time
* best epoch
* stopped epoch
* early stopping status

These metrics are useful because the goal is not only to reduce prediction error, but also to understand whether regularisation improves the stability and solver behaviour of the learned dynamics.

## 📈 Outputs

Each experiment saves plots such as:

* `loss_vs_epoch.png`
* `grad_vs_epoch.png`
* `loss_vs_time.png`
* `full_data_loss_vs_epoch.png`
* `nfe_vs_epoch.png`
* `steps_vs_epoch.png`
* `jacobian_vs_epoch.png`
* `kinetic_vs_epoch.png`
* `trajectory_compare.png`
* `error_vs_time.png`

During training, the scripts may also save epoch-wise plots such as:

* `pred_epoch_XXXXXX.png`
* `loss_grad_epoch_XXXXXX.png`

The scripts also save BSON result files:

* `results.bson`

These files store experiment outputs such as trained parameters, losses, metrics, and final predictions.

## ▶️ How to Run

Open Julia in the project folder.

To run the baseline versus Jacobian plus kinetic regularisation experiment:

```julia
include("compare_rober.jl")
```

Or from the terminal:

```bash
julia compare_rober.jl
```

To run the baseline versus Jacobian-only regularisation experiment:

```julia
include("compare_rober_jonly.jl")
```

Or from the terminal:

```bash
julia compare_rober_jonly.jl
```

## 📦 Julia Packages Used

This project uses the following Julia packages:

* DiffEqFlux
* OrdinaryDiffEq
* Flux
* PyPlot
* ForwardDiff
* LinearAlgebra
* Random
* Statistics
* Printf
* BSON

## 📝 Suggested Repository Structure

A clean GitHub repository structure could be:

```text
rober-neuralode-regularisation/
├── compare_rober.jl
├── compare_rober_jonly.jl
├── README.md
├── Project.toml
├── Manifest.toml
├── figs/
└── results/
```

If the generated `figs/` and `results/` folders become large, they can be added to `.gitignore`. If you want to show example outputs on GitHub, keep only selected figures and ignore the rest.

## 🧾 Notes

* The ROBER system is a stiff chemical kinetics problem.
* The experiment uses logarithmically spaced time points from $10^{-5}$ to $10^5$.
* The baseline model has no regularisation.
* `compare_rober.jl` uses both Jacobian and kinetic regularisation.
* `compare_rober_jonly.jl` uses Jacobian regularisation only.
* The maximum epoch budget is high, but early stopping is used.
* Results may differ slightly between runs depending on the random initialization of the neural network.

## 🙏 Acknowledgement

This project is built using the Julia SciML ecosystem.

The experiment is part of a study on improving Neural ODE behaviour for stiff dynamical systems using regularisation-based stabilisation methods.
