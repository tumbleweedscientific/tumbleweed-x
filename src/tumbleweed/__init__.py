"""Tumbleweed-X: Omni-Bio (DNA / AA / Small Molecule) extension for Qwen4-35B-A3B."""

from .bio_engram import BioEngramConfig, CanonicalBioEngram
from .projectors import ModalityProjectorConfig, OmniBioProjectors, PerceiverBioProjector
from .qwen4_patch import (
    CPUOffloadFP8TextEngram,
    TextEngramBypassAndBioEngram,
    expand_embeddings_and_lm_head,
    extract_trainable_delta,
    load_trainable_delta,
    save_trainable_delta,
)
from .tokenizer_bio import TumbleweedBioTokenizer
from .tracking import SwanLabConfig, SwanLabTracker
from .vocab_spec import (
    BIO_SPECIAL_TOKENS,
    EXTENDED_VOCAB_SIZE,
    QWEN4_BASE_VOCAB_SIZE,
    BioVocabSpec,
    get_default_bio_vocab_spec,
)

__all__ = [
    "BIO_SPECIAL_TOKENS",
    "EXTENDED_VOCAB_SIZE",
    "QWEN4_BASE_VOCAB_SIZE",
    "BioEngramConfig",
    "BioVocabSpec",
    "CPUOffloadFP8TextEngram",
    "CanonicalBioEngram",
    "ModalityProjectorConfig",
    "OmniBioProjectors",
    "PerceiverBioProjector",
    "SwanLabConfig",
    "SwanLabTracker",
    "TextEngramBypassAndBioEngram",
    "TumbleweedBioTokenizer",
    "expand_embeddings_and_lm_head",
    "extract_trainable_delta",
    "get_default_bio_vocab_spec",
    "load_trainable_delta",
    "save_trainable_delta",
]
