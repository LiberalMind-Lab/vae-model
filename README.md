# Spatiotemporal Video VAE

**LiberalMind — Video Representation Learning**

A 3D Variational Autoencoder for learning compact spatiotemporal representations from video sequences.

## Overview

This project implements a convolutional 3D Variational Autoencoder (VAE) designed to encode and reconstruct video sequences.

The architecture combines:

- 3D convolutions for spatiotemporal feature extraction.
- Causal temporal processing in the encoder.
- Hierarchical spatial and temporal downsampling.
- Learned latent representations with Gaussian sampling.
- Multiscale upsampling and video reconstruction.
- Spatial patchification to reduce computational overhead.

The model is designed as a video representation component for larger world-model and video-prediction systems.

## Architecture

The model consists of two primary components:

### 1. Encoder

The encoder transforms an RGB video tensor into a compact latent distribution.

**Input:**

`[B, 3, T, H, W]`

**Configuration:**

| Parameter | Value |
|---|---:|
| Input channels | 3 |
| Patch size | 4 × 4 |
| Channel progression | 128 → 256 → 512 → 512 |
| Residual blocks | 18 |
| Latent channels | 128 |
| Convolution | 3D |
| Temporal processing | Causal |

The encoder uses four hierarchical downsampling stages:

1. Spatial downsampling.
2. Temporal downsampling.
3. Joint spatiotemporal downsampling.
4. Joint spatiotemporal downsampling.

The output consists of:

- `mu`: latent mean.
- `logvar`: latent log-variance.

### 2. Decoder

The decoder reconstructs video sequences from latent representations.

**Configuration:**

| Parameter | Value |
|---|---:|
| Latent channels | 128 |
| Initial channels | 1024 |
| Channel progression | 1024 → 512 → 512 → 256 → 128 |
| Residual blocks | 16 |
| Upsampling stages | 4 |
| Output channels | 3 |

The decoder uses non-causal 3D convolutions and hierarchical spatiotemporal upsampling.

## Latent Representation

The model uses Gaussian reparameterization:

```python
z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
```

The log-variance is constrained for numerical stability:

```python
logvar = logvar.clamp(-30, 20)
```

The VAE forward pass returns:

```python
reconstruction, mu, logvar = vae(video)
```

## Video Processing

The implementation includes a spatial patchification mechanism with:

```python
P = 4
```

This converts each 4 × 4 spatial patch into channels before convolutional processing.

The inverse operation restores the original spatial resolution after decoding.

Temporal compression is implemented through temporal rearrangement and channel aggregation, rather than conventional interpolation-based downsampling.

## Reconstruction Evaluation

The repository includes an inference procedure for evaluating reconstruction quality on video segments.

The evaluation pipeline:

1. Loads a video using PyAV.
2. Extracts a sequence of 33 consecutive frames.
3. Converts RGB frames into normalized PyTorch tensors.
4. Loads the trained VAE checkpoint.
5. Encodes the sequence into its latent mean.
6. Reconstructs the video using the decoder.
7. Computes mean absolute reconstruction error.
8. Exports a side-by-side comparison video.

### Example

```python
vae = VAE()
vae.load_state_dict(
    torch.load("vae_run/last.pt", map_location="cpu")["model"]
)
vae.eval()

with torch.no_grad():
    mu, logvar = vae.enc(video)
    reconstruction = vae.dec(mu).clamp(-1, 1)

l1 = (reconstruction - video).abs().mean()
```

### Reconstruction Metrics

The evaluation reports:

- Latent standard deviation (`mu.std()`).
- Mean log-variance (`logvar.mean()`).
- Mean absolute reconstruction error (L1).

The reconstruction comparison is exported as an MP4 file containing the original and reconstructed sequences side by side.

## Requirements

- Python
- PyTorch
- NumPy
- PyAV

Install dependencies:

```bash
pip install torch numpy av
```

## Repository Structure

```text
.
├── vae.py
├── vae_run/
│   └── last.pt
└── wm1b_run/
    └── vae_recon_compare.mp4
```

## Intended Application

This VAE is intended to provide compressed visual representations for downstream world-model learning.

Potential applications include:

- Video representation learning.
- Latent-space dynamics modeling.
- World-model architectures.
- Visual prediction.
- Robotics simulation and visual observation processing.

The encoder provides a temporally structured latent representation that can serve as input to a separate dynamics model.

## Technical Notes

- Encoder convolutions use causal temporal padding.
- Decoder convolutions use non-causal temporal processing.
- Latent sampling uses the Gaussian reparameterization trick.
- Spatial and temporal resolution changes are implemented through rearrangement operations.
- Reconstruction evaluation uses the latent mean rather than stochastic sampling.

**Project:** LiberalMind  
**Component:** Spatiotemporal Video VAE  
**Framework:** PyTorch
