"""GaussianDiT: 3D Gaussian scene generation with spatial latent diffusion.

    gaussiandit.data   tiled Gaussian store, scene readers, units and manifests
    gaussiandit.vae    GaussianVAE (Chorus encoder, hierarchical Gaussian decoder), training, encode / decode
    gaussiandit.dit    GaussianDiT (flow-matching Transformer over latent tokens), training, sampling

    from gaussiandit import GaussianDiTPipeline
    pipe = GaussianDiTPipeline.from_pretrained("GaussianDiT/GaussianDiT-B")
"""
__version__ = "1.0.0"


def __getattr__(name):            # lazy: importing the package does not import torch / Chorus
    if name == "GaussianDiTPipeline":
        from gaussiandit.pipeline import GaussianDiTPipeline
        return GaussianDiTPipeline
    raise AttributeError(name)
