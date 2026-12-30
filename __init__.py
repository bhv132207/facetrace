"""FaceTrace model wrappers package."""

from .base import BaseModelWrapper, ModelUnavailableError
from .adaface import AdaFaceModel, combine_scores, cosine_similarity, similarity_to_percent
from .sd15_inpainting import (
    SD15InpaintingModel,
    composite_unmasked_original,
    match_color_lab,
    mirror_visible_half,
)
from .codeformer import CodeFormerModel

__all__ = [
    "BaseModelWrapper",
    "ModelUnavailableError",
    "AdaFaceModel",
    "combine_scores",
    "cosine_similarity",
    "similarity_to_percent",
    "SD15InpaintingModel",
    "composite_unmasked_original",
    "match_color_lab",
    "mirror_visible_half",
    "CodeFormerModel",
]
