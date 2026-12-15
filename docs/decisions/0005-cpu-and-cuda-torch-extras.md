# ADR 0005: Torch as `cpu` / `cu128` extras

Date: 2026-12-15 | Status: accepted

The CUDA 12.8 torch wheel is ~2.6 GB. On the link available during this work it repeatedly timed out. The
`pyproject.toml` therefore declares two mutually exclusive extras so that either build can be locked and
installed from one `uv.lock`:

    uv sync --extra cu128     # NVIDIA GPU (the lock pins torch 2.11.0+cu128)
    uv sync --extra cpu

Experiments reported here were run with the CPU build. The training loop enables fp16 autocast + GradScaler
only when CUDA is present, so AMP is implemented but was not exercised on a GPU in this session.
