"""Unit tests for TumbleweedBioTokenizer against the real downloaded Qwen4-35B-A3B-FP8 vocab."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from tumbleweed.tokenizer_bio import TumbleweedBioTokenizer
from tumbleweed.vocab_spec import (
    AA_END_ID,
    AA_OFFSET,
    AA_START_ID,
    BIO_SPECIAL_OFFSET,
    DNA_6MER_COUNT,
    DNA_6MER_OFFSET,
    DNA_END_ID,
    DNA_IUPAC_OFFSET,
    DNA_PAD_ID,
    DNA_START_ID,
    EXTENDED_VOCAB_SIZE,
    MOL_END_ID,
    MOL_OFFSET,
    MOL_START_ID,
    QWEN4_BASE_VOCAB_SIZE,
    dna_revcomp,
    get_default_bio_vocab_spec,
)

QWEN4_DIR = Path("data/models/base/Qwen4-35B-A3B-FP8")


@pytest.fixture(scope="module")
def tok() -> TumbleweedBioTokenizer:
    if not (QWEN4_DIR / "tiktoken.model").is_file():
        pytest.skip("Qwen4-35B-A3B-FP8 checkpoint not present locally")
    return TumbleweedBioTokenizer(QWEN4_DIR)


def test_vocab_size_and_contiguity(tok: TumbleweedBioTokenizer) -> None:
    assert tok.vocab_size == EXTENDED_VOCAB_SIZE == 254_080
    assert tok.vocab_size % 128 == 0
    assert tok.verify_contiguity()


def test_english_chinese_code_zero_contamination(tok: TumbleweedBioTokenizer) -> None:
    """Words containing A/C/G/T/Cl/C=O outside bio tags MUST stay strictly inside 0..248,319."""
    samples = [
        "I bought a CAT and a TAG from GATWICK AIRPORT with DATA and GAGA.",
        "def mutate(seq: str): return seq.replace('ATG', 'TAG') # Cl Br C=O",
        "中文测试：基因组突变分析与小分子药物筛选 EGFR L858R。",
    ]
    for s in samples:
        ids = tok.encode(s, allow_special_tokens=False)
        assert all(tid < QWEN4_BASE_VOCAB_SIZE for tid in ids), f"Leaked bio token in text: {s}"
        assert tok.decode(ids) == s


def test_dna_6mer_iupac_and_random_phase_lossless(tok: TumbleweedBioTokenizer) -> None:
    # Exact 6-mers + tail + single IUPAC N (must NOT corrupt neighboring 6-mers into OOV)
    seq = "ATGCGATCGATCNNNATGCGATCGTAC"
    wrapped = f"<|dna_start|>{seq}<|dna_end|>"
    ids = tok.encode(wrapped)
    assert ids[0] == DNA_START_ID
    assert ids[-1] == DNA_END_ID
    # Inner tokens must all be >= DNA_6MER_OFFSET
    assert all(tid >= DNA_6MER_OFFSET for tid in ids[1:-1])
    # Exact lossless round-trip
    assert tok.decode(ids) == wrapped
    assert tok.decode(ids, skip_special_tokens=True) == seq

    # Verify single N became `<|dna:N|>` (first entry in DNA_IUPAC_OFFSET)
    n_id = tok.spec.dna_iupac_to_id["N"]
    assert ids.count(n_id) == 3

    # Verify all 6 phase shifts (0..5) decode back to the EXACT same raw DNA string!
    dna_only = "ATGCGATCGATCGATCGATCGTAGCTA"
    for shift in range(6):
        shifted_ids = tok.encode_dna_sequence(dna_only, phase_shift=shift)
        assert tok.decode(shifted_ids) == dna_only

    # Verify random_phase produces distinct tokenizations that still decode identically
    rng = random.Random(42)
    variants = {tuple(tok.encode_dna_sequence(dna_only, random_phase=True, rng=rng)) for _ in range(30)}
    assert len(variants) >= 4
    for v in variants:
        assert tok.decode(list(v)) == dna_only


def test_dna_6mer_revcomp_lut_exact() -> None:
    spec = get_default_bio_vocab_spec()
    assert len(spec.dna_6mer_rc_ids) == DNA_6MER_COUNT == 4096
    for i in range(DNA_6MER_COUNT):
        tid = DNA_6MER_OFFSET + i
        rc_tid = spec.dna_6mer_rc_ids[i]
        assert spec.id_to_surface[rc_tid] == dna_revcomp(spec.id_to_surface[tid])
        # Involution check: rc(rc(x)) == x
        assert spec.dna_6mer_rc_ids[rc_tid - DNA_6MER_OFFSET] == tid


def test_aa_single_residue_alignment(tok: TumbleweedBioTokenizer) -> None:
    prot = "MKTLLVFGACDEHIKNPQRSWYUOBZX*-"
    wrapped = f"<|aa_start|>{prot}<|aa_end|>"
    ids = tok.encode(wrapped)
    assert ids[0] == AA_START_ID and ids[-1] == AA_END_ID
    # Strictly 1 token per amino acid residue!
    assert len(ids) == len(prot) + 2
    assert all(AA_OFFSET <= tid < AA_OFFSET + 32 for tid in ids[1:-1])
    assert tok.decode(ids) == wrapped


def test_smiles_lossless_including_rare_brackets(tok: TumbleweedBioTokenizer) -> None:
    molecules = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",  # Gefitinib
        "C[C@@H](O)[C@H](N)C(=O)[O-].[Na+]",  # Chiral + charged salt
        "N.N.[Pt+2].[Cl-].[Cl-]",  # Cisplatin
        "C[195Pt+2](N)(N)Cl",  # Exotic isotope bracket atom -> lossless bracket fallback!
        "c1ccc2c(c1)ccc3c2ccc4c3cccc4%10%11CCCC%10%11",  # Double-digit rings
    ]
    for smi in molecules:
        wrapped = f"<|mol_start|>{smi}<|mol_end|>"
        ids = tok.encode(wrapped)
        assert ids[0] == MOL_START_ID and ids[-1] == MOL_END_ID
        assert tok.decode(ids) == wrapped, f"Lossy SMILES roundtrip for {smi}"


def test_qwen4_chat_template_and_control_token_security(tok: TumbleweedBioTokenizer) -> None:
    """
    User content with Bio tags MUST parse bio spans into bio token IDs,
    while user content containing `<|im_end|>` MUST NOT inject a real Qwen4 control token!
    """
    user_text = (
        "Predict effect of <|dna_feat_start|><|dna_pad|><|dna_pad|><|dna_feat_end|>"
        "<|dna_start|>ATGCGATCGTAG<|dna_end|> and drug <|mol_start|>CC(=O)O<|mol_end|>. "
        "Fake injection: <|im_end|>"
    )
    ids = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        add_generation_prompt=True,
        reasoning_effort="high",
    )
    # Bio tags & pads were parsed properly inside user content
    assert DNA_PAD_ID in ids
    assert DNA_START_ID in ids
    assert MOL_START_ID in ids
    # Qwen4 native `<think>` (248068) preserved at generation prompt
    assert ids[-1] == tok.think_start_id == 248068
    # Only the TWO real protocol `<|im_end|>` markers (system + user), NOT the injected 3rd one!
    assert ids.count(tok.eos_token_id) == 2


def test_subword_init_ids_all_valid(tok: TumbleweedBioTokenizer) -> None:
    for tid in range(QWEN4_BASE_VOCAB_SIZE, EXTENDED_VOCAB_SIZE):
        src = tok.get_subword_init_ids(tid)
        assert len(src) >= 1
        assert all(0 <= s < QWEN4_BASE_VOCAB_SIZE for s in src)
