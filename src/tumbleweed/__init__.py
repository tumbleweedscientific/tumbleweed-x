"""Tumbleweed-X: Omni-Bio (DNA / AA / Small Molecule) extension for Qwen4-35B-A3B."""

from .bio_engram import BioEngramConfig, CanonicalBioEngram
from .data_phase0 import (
    PackedPhase0Dataset,
    Phase0EvalSets,
    Phase0SplitManifest,
    build_phase0_eval_sets,
    build_stratified_splits,
    format_dna_for_tumbleweed,
    parse_finedna_record,
    reverse_complement_dna,
)
from .projectors import ModalityProjectorConfig, OmniBioProjectors, PerceiverBioProjector
from .qwen4_patch import (
    CPUOffloadFP8TextEngram,
    PHASE0_LORA_TARGET_REGEX,
    Phase0PatchConfig,
    Phase0PatchedBundle,
    TextEngramBypassAndBioEngram,
    bio_doc_ids_context,
    build_tiny_qwen4_for_smoke_test,
    enable_a100_fp8_w8a16_compat,
    expand_embeddings_and_lm_head,
    extract_trainable_delta,
    load_qwen4_base_model,
    load_trainable_delta,
    patch_qwen4_for_phase0,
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
    "PHASE0_LORA_TARGET_REGEX",
    "QWEN4_BASE_VOCAB_SIZE",
    "BioEngramConfig",
    "BioVocabSpec",
    "CPUOffloadFP8TextEngram",
    "CanonicalBioEngram",
    "ModalityProjectorConfig",
    "OmniBioProjectors",
    "PackedPhase0Dataset",
    "PerceiverBioProjector",
    "Phase0EvalSets",
    "Phase0PatchConfig",
    "Phase0PatchedBundle",
    "Phase0SplitManifest",
    "SwanLabConfig",
    "SwanLabTracker",
    "TextEngramBypassAndBioEngram",
    "TumbleweedBioTokenizer",
    "bio_doc_ids_context",
    "build_phase0_eval_sets",
    "build_stratified_splits",
    "build_tiny_qwen4_for_smoke_test",
    "expand_embeddings_and_lm_head",
    "extract_trainable_delta",
    "format_dna_for_tumbleweed",
    "get_default_bio_vocab_spec",
    "load_qwen4_base_model",
    "load_trainable_delta",
    "parse_finedna_record",
    "patch_qwen4_for_phase0",
    "reverse_complement_dna",
    "save_trainable_delta",
]
