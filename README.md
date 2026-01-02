# GPU-Accelerated Derivatives Analytics

**Author: Dr. Supreeth Mysore**

A high-performance framework for derivatives pricing, risk management, and portfolio analytics using NVIDIA H100 GPU acceleration. This library implements Monte Carlo simulation, finite difference methods, and Fourier-based pricing techniques optimized for GPU execution.

## Overview

Derivatives analytics requires computationally intensive calculations that benefit enormously from GPU parallelization:

- **Monte Carlo Pricing** - 1000x speedup for path-dependent options
- **Greeks Calculation** - Real-time sensitivities for trading desks
- **Volatility Surfaces** - Instant calibration and interpolation
- **Portfolio Valuation** - Sub-second pricing of complex portfolios

## Key Features

### 1. Option Pricing Models
- Black-Scholes-Merton analytical solutions
- Binomial and trinomial trees on GPU
- Monte Carlo with variance reduction
- Finite difference methods (explicit/implicit/Crank-Nicolson)

### 2. Exotic Options
- Asian options (arithmetic/geometric)
- Barrier options (up/down, in/out)
- Lookback options
- Basket options
- Rainbow options

### 3. Stochastic Volatility Models
- Heston model with COS method
- SABR calibration
- Local volatility (Dupire)
- Jump-diffusion models (Merton, Kou)

### 4. Interest Rate Derivatives
- Swaptions pricing
- Cap/floor valuation
- CMS products
- Bermudan swaptions with LSM

### 5. Risk Management
- Greeks (Delta, Gamma, Vega, Theta, Rho)
- Vega surface computation
- Scenario analysis
- XVA calculations (CVA, DVA, FVA)

## Hardware Requirements

- NVIDIA H100 80GB HBM3 (recommended)
- NVIDIA A100 40GB/80GB (supported)
- 64GB+ system RAM
- NVMe storage for market data

## Software Dependencies

```yaml
name: gpu_derivatives
channels:
  - rapidsai
  - nvidia
  - conda-forge
dependencies:
  - python=3.11
  - cudatoolkit=12.2
  - cupy=13.0
  - numba=0.59
  - numpy=1.26
  - scipy=1.12
  - pandas=2.1
  - matplotlib=3.8
  - plotly=5.18
  - jupyterlab=4.0
  - pytorch=2.2
  - pytorch-cuda=12.1
```

## Installation

```bash
git clone https://github.com/drmysore/gpu-derivatives-analytics.git
cd gpu-derivatives-analytics
conda env create -f environment.yml
conda activate gpu_derivatives
```

## Repository Structure

```
gpu-derivatives-analytics/
├── README.md
├── environment.yml
├── notebooks/
│   ├── 01_black_scholes_gpu.ipynb
│   ├── 02_monte_carlo_pricing.ipynb
│   ├── 03_exotic_options.ipynb
│   ├── 04_stochastic_volatility.ipynb
│   ├── 05_interest_rate_models.ipynb
│   ├── 06_finite_difference.ipynb
│   ├── 07_greeks_computation.ipynb
│   ├── 08_portfolio_valuation.ipynb
│   └── 09_xva_calculations.ipynb
├── src/
│   ├── __init__.py
│   ├── black_scholes.py
│   ├── monte_carlo.py
│   ├── binomial.py
│   ├── finite_difference.py
│   ├── heston.py
│   ├── sabr.py
│   ├── exotic.py
│   ├── greeks.py
│   └── xva.py
├── cuda_kernels/
│   ├── mc_paths.cu
│   ├── pde_solver.cu
│   └── fft_pricing.cu
└── tests/
```

## Performance Benchmarks

| Operation | CPU Time | GPU Time | Speedup |
|-----------|----------|----------|---------|
| BS pricing (10M options) | 12.3s | 0.008s | 1538x |
| MC vanilla (1M paths) | 45.2s | 0.042s | 1076x |
| MC Asian (1M paths) | 89.7s | 0.078s | 1150x |
| Heston calibration | 156.2s | 0.89s | 175x |
| Greeks (Delta, Gamma, Vega) | 34.1s | 0.024s | 1421x |
| Portfolio (10K positions) | 234.5s | 0.45s | 521x |

## Quick Start Example

```python
import cupy as cp
from src.black_scholes import GPUBlackScholes
from src.monte_carlo import GPUMonteCarlo

# Black-Scholes pricing for 1 million options
bs = GPUBlackScholes()

prices = bs.call_price(
    S=cp.ones(1_000_000) * 100,
    K=cp.linspace(80, 120, 1_000_000),
    T=cp.ones(1_000_000) * 0.25,
    r=0.05,
    sigma=0.20
)

# Greeks in parallel
delta, gamma, vega = bs.greeks(
    S=100, K=100, T=0.25, r=0.05, sigma=0.20
)

# Monte Carlo for path-dependent options
mc = GPUMonteCarlo(n_paths=10_000_000, n_steps=252)
asian_price = mc.asian_call(S0=100, K=100, T=1.0, r=0.05, sigma=0.20)
```

## Advanced Topics

### Heston Model Pricing

```python
from src.heston import GPUHeston

heston = GPUHeston(
    v0=0.04,      # Initial variance
    kappa=2.0,    # Mean reversion speed
    theta=0.04,   # Long-run variance
    sigma=0.3,    # Vol of vol
    rho=-0.7      # Correlation
)

# Price using COS method
price = heston.call_price_cos(S=100, K=100, T=1.0, r=0.05)

# Calibrate to market data
heston.calibrate(market_prices, strikes, maturities)
```

### XVA Calculations

```python
from src.xva import GPUXVA

xva = GPUXVA(portfolio, counterparty_curve, funding_curve)

# Credit Value Adjustment
cva = xva.calculate_cva(n_simulations=1_000_000)

# Funding Value Adjustment
fva = xva.calculate_fva(n_simulations=1_000_000)
```

## Mathematical Background

The library implements rigorous numerical methods:

1. **Monte Carlo**: Antithetic variates, control variates, importance sampling
2. **Finite Difference**: Theta-schemes with stability analysis
3. **Fourier Methods**: COS method, FFT-based pricing
4. **Calibration**: Levenberg-Marquardt, differential evolution

## Citation

```bibtex
@misc{mysore2024gpuderivatives,
  author = {Mysore, Supreeth},
  title = {GPU-Accelerated Derivatives Analytics},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/drmysore/gpu-derivatives-analytics}
}
```

## License

MIT License

Copyright (c) 2024 Dr. Supreeth Mysore

## Contact

- Author: Dr. Supreeth Mysore
- GitHub: [@drmysore](https://github.com/drmysore)
