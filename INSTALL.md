# Installation

| Requirement | Details |
|---|---|
| Platform | Linux x86_64, Python 3.10 |
| GPU | NVIDIA, compute capability ≥ 8.0 (Ampere or newer). FlashAttention-2 and bf16 autocast are used throughout. |
| GPUs used for the paper | A100 (40 / 80 GB), RTX A6000 (48 GB), H100 / H200, RTX PRO 6000 Blackwell |
| Tested stack | torch 2.5.1 + CUDA 12.1 wheels, flash-attn 2.7.4.post1, spconv-cu121 2.3.8, torch-scatter 2.1.2, gsplat 1.5.3, Chorus @ `ba0cee2c` |

## 1. Environment

With conda: one file installs Python, the CUDA compiler for gsplat's build, PyTorch and every pinned package.

```bash
conda env create -f environment.yml
conda activate gaussiandit
pip install -e .            # this repository (package `gaussiandit`)
```

Without conda: you need a CUDA 12.x toolkit with `nvcc` and a host compiler that `nvcc` accepts.

```bash
python3.10 -m venv gaussiandit && source gaussiandit/bin/activate
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install spconv-cu121==2.3.8 cumm-cu121==0.7.11
pip install torch-scatter==2.1.2+pt25cu121 -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
pip install -r requirements.txt
pip install -e .
```

## 2. gsplat build

gsplat 1.5.3 ships its CUDA kernels as source; there is no prebuilt 1.5.3 wheel for torch 2.5. The kernels compile
the first time `gsplat.rasterization` is used. The build takes about 25 minutes and is cached in
`$TORCH_EXTENSIONS_DIR`.

```bash
# conda environment from environment.yml: use its own nvcc and g++
export CUDA_HOME=$CONDA_PREFIX
export CUDA_INC_PATH=$CONDA_PREFIX/targets/x86_64-linux/include   # conda-forge CUDA keeps its headers here
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export NVCC_PREPEND_FLAGS="-ccbin $CXX"
export TORCH_EXTENSIONS_DIR=$HOME/.cache/gaussiandit_torch_ext     # any persistent, writable directory
export TORCH_CUDA_ARCH_LIST="8.0;8.6;9.0"                          # or only your GPU, e.g. "8.0" (faster build)
python -c "from gsplat.cuda._backend import _C; assert _C is not None; print('gsplat ok')"
```

Build once, in a single process, **before** you launch multi-GPU training. Several ranks compiling into the same
directory at once collide.

If the build fails with `exception specification is incompatible ... sinpi / cospi`, the host's system headers
(glibc ≥ 2.41) are being mixed with an older CUDA. Use nvcc and g++ from the same conda environment, as above.

## 3. Chorus

The VAE encoder is the PTv3 backbone of [Chorus](https://github.com/GaussianWorld/Chorus). Use a git checkout at the
commit the VAE was trained with:

```bash
git clone https://github.com/GaussianWorld/Chorus.git
git -C Chorus checkout ba0cee2cd18a9cd847fd2de4e609b74e09d11b5d
export PYTHONPATH=$PWD/Chorus:$PYTHONPATH          # the repository root (it contains the `chorus` package)
```

- **Dependencies.** Only the encoder path of Chorus is used (`chorus.configs`,
  `chorus.models.point_transformer_v3m2_sonata`). It needs torch, spconv, torch-scatter, timm, addict and
  flash-attn, all installed above. You do not need Chorus's own environment file (open3d, ocnn, pointops, CLIP, ...).
- **Revision check.** When a model is built, `git rev-parse HEAD` is checked against `ba0cee2c`.
  - A different commit raises an error. Set `GAUSSIANDIT_ALLOW_CHORUS_MISMATCH=1` to override.
  - If git cannot read the checkout, you get only a warning. This happens, for example, for a non-editable pip
    install, or a checkout owned by another user: `git config --global --add safe.directory <path>`.
- **Pretrained weights.** `lang-dino-enc-pretrain-scan-ppv2-mp3d-mcmc.pth` is on Hugging Face at
  [SceneSplatPro/Chorus](https://huggingface.co/SceneSplatPro/Chorus); access must be requested. You need it only to
  train a VAE from scratch. The released GaussianVAE checkpoint already contains the fine-tuned backbone.

## 4. Check the installation

```bash
python -c "import torch, flash_attn_2_cuda, spconv.pytorch, torch_scatter, chorus; \
from chorus.models.point_transformer_v3m2_sonata import PointTransformerV3; \
from gsplat.cuda._backend import _C; assert _C is not None; \
print('ok', torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
python -m pytest -q          # CPU tests (no data or GPU needed)
```

## Weights downloaded on first use

On a machine without internet, pre-fill `$TORCH_HOME/hub/checkpoints` with these files:
- `inception_v3_google-0cc3c7bd.pth`: torchvision Inception-v3 for FID / KID / IS. This is not pytorch-fid's
  TF-ported Inception, so FID values are comparable within this protocol only.
- `alexnet-owt-7be5be79.pth`: LPIPS (AlexNet), used in validation and evaluation.

## Blackwell GPUs (sm_120)

torch 2.5.1 + cu121 has no sm_120 kernels. On RTX PRO 6000 Blackwell we used this stack, with every other pin the
same:

| Package | Version | Source |
|---|---|---|
| torch / torchvision | 2.8.0 / 0.23.0 | CUDA 12.8 wheels (`--index-url https://download.pytorch.org/whl/cu128`) |
| flash-attn | 2.8.3.post1 | prebuilt wheel `flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp310-cp310-linux_x86_64.whl` |
| spconv / cumm | spconv-cu126 2.3.8 / cumm-cu126 0.7.11 | PyPI |
| torch-scatter | 2.1.2 | `-f https://data.pyg.org/whl/torch-2.8.0+cu128.html` |
| gsplat | 1.5.3 | JIT build with `TORCH_CUDA_ARCH_LIST=12.0` |

## Memory

- **Defaults** of the VAE's memory guards are sized for 96 GB GPUs. These guards are the training fine-cell cap and
  the evaluation chunk and decode caps.
- **Smaller GPUs** scale the guards down automatically. The checks of this release ran on 48 GB A6000s.
- **Early validation.** In the first thousands of VAE updates the decoder still over-predicts occupancy, so
  validation decodes many cells and can run out of memory on GPUs below 80 GB. Such a scene is recorded as a
  validation failure and training continues.
- **Fixed sizing.** `GAUSSIANDIT_MEM_GIB=<GB>` sizes a run for a fixed memory, so that it trains and evaluates the
  same on every GPU type.
