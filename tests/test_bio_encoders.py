"""
End-to-end verification tests for Phase 1/2 frozen bio encoders and the content-addressed feature bank.

Verifies:
  1. Pure-PyTorch Uni-Mol (`mol_pre_no_h_220816.pt`, `strict=True`) + SE(3) rotation/translation invariance
  2. Native transformers 5.x ESMC-600M (`D=1152`) + ultra-long (>2,044 aa) sliding window
  3. NT-v2 500M (`strict=True` under transformers 5.x shim, `D=1024`) + dynamic length-sorted batching
  4. Ragged-packed BF16 shard writer & O(1) `FeatureBankReader` across `core/` and `phase2/`
  5. Canonicalization, SELFIES decoding, and content hashing
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tumbleweed.bio_encoders import (
    ESMCProteinEncoder,
    NTv2DNAEncoder,
    PurePyTorchUniMolEncoder,
    adaptive_pool_1d,
    canonicalize_aa,
    canonicalize_dna,
    canonicalize_smiles,
    selfies_to_canonical_smiles,
    seq_sha256,
)
from tumbleweed.feature_bank import FeatureBankReader, write_feature_shard

ENCODERS_ROOT = Path("data/models/encoders")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_canonicalization_selfies_and_pooling():
    assert canonicalize_dna("  acgt\nnry ") == "ACGTNNN"
    assert canonicalize_aa(" mktll*\n ") == "MKTLL"
    can1 = canonicalize_smiles("CC(=O)Oc1ccccc1C(=O)O")
    can2 = canonicalize_smiles("O=C(O)c1ccccc1OC(C)=O")
    assert can1 is not None and can1 == can2

    sf_smi = selfies_to_canonical_smiles("[C][C][O]")
    assert sf_smi == "CCO"

    x_small = torch.randn(10, 16, dtype=torch.bfloat16)
    assert torch.equal(adaptive_pool_1d(x_small, max_vecs=64), x_small)

    x_large = torch.randn(300, 16, dtype=torch.bfloat16)
    pooled = adaptive_pool_1d(x_large, max_vecs=64)
    assert pooled.shape == (64, 16)
    assert pooled.dtype == torch.bfloat16
    assert torch.isfinite(pooled).all()


@pytest.mark.skipif(
    not (ENCODERS_ROOT / "Uni-Mol-Models" / "mol_pre_no_h_220816.pt").is_file(),
    reason="Local Uni-Mol weights not present",
)
def test_unimol_strict_load_se3_invariance_and_smiles_batch():
    enc = PurePyTorchUniMolEncoder(ENCODERS_ROOT / "Uni-Mol-Models", device=DEVICE, num_workers=1)

    # 1. Exact SE(3) rotation + translation invariance test on arbitrary 3D geometry
    atoms = ["C", "C", "O", "N", "C", "F"]
    rng = np.random.default_rng(123)
    coords = rng.normal(size=(len(atoms), 3)).astype(np.float32)

    # Generate random orthogonal rotation matrix (det = +1) and translation vector
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    rot = q.astype(np.float32)
    trans = np.array([17.5, -42.1, 8.9], dtype=np.float32)
    coords_transformed = coords @ rot.T + trans

    out_orig = enc.encode_precomputed_coords([atoms], [coords], max_vecs=64)[0]
    out_rot = enc.encode_precomputed_coords([atoms], [coords_transformed], max_vecs=64)[0]
    assert out_orig.shape == (1 + len(atoms), 512)
    assert out_orig.dtype == torch.bfloat16
    assert torch.isfinite(out_orig).all()
    # BF16 has 7 mantissa bits (1 ULP = 0.015625 for values in [2, 4)); check cosine & allclose
    cos = torch.nn.functional.cosine_similarity(out_orig.float(), out_rot.float(), dim=-1).min().item()
    assert cos > 0.99999, f"SE(3) cosine invariance violated: min_cos={cos}"
    assert torch.allclose(out_orig.float(), out_rot.float(), rtol=1e-2, atol=2e-2)

    # 2. End-to-end SMILES -> RDKit ETKDGv3 -> Uni-Mol batch encoding
    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin (13 heavy atoms)
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # Caffeine (14 heavy atoms)
        "CCO",  # Ethanol (3 heavy atoms)
    ]
    embs, modes = enc.encode_smiles(smiles, max_vecs=64)
    assert len(embs) == 3
    assert modes == [3, 3, 3]
    assert embs[0].shape == (1 + 13, 512)
    assert embs[2].shape == (1 + 3, 512)
    for e in embs:
        assert e.dtype == torch.bfloat16 and torch.isfinite(e).all()


@pytest.mark.skipif(
    not (ENCODERS_ROOT / "ESMC-600M" / "model.safetensors").is_file(),
    reason="Local ESMC-600M weights not present",
)
def test_esmc_600m_short_and_ultralong_sliding_window():
    enc = ESMCProteinEncoder(ENCODERS_ROOT / "ESMC-600M", device=DEVICE)
    seqs = [
        "MKTLLLTLVVVTIVCLDLGYT",  # 21 aa (lossless)
        "ACDEFGHIKLMNPQRSTVWY" * 15,  # 300 aa -> pooled to 128
        "MKTLLLTLVVVTIVCLDLGYT" * 120,  # 2,520 aa -> triggers overlapping sliding window!
    ]
    embs = enc.encode_sequences(seqs, max_vecs=128, max_tokens_per_batch=4096)
    assert len(embs) == 3
    assert embs[0].shape == (21, 1152)
    assert embs[1].shape == (128, 1152)
    assert embs[2].shape == (128, 1152)
    for e in embs:
        assert e.dtype == torch.bfloat16 and torch.isfinite(e).all()
        assert e.float().std().item() > 1e-3


@pytest.mark.skipif(
    not (ENCODERS_ROOT / "nucleotide-transformer-v2-500m-multi-species" / "model.safetensors").is_file(),
    reason="Local NT-v2 500M weights not present",
)
def test_ntv2_500m_strict_load_and_dynamic_batching():
    enc = NTv2DNAEncoder(
        ENCODERS_ROOT / "nucleotide-transformer-v2-500m-multi-species", device=DEVICE
    )
    seqs = [
        "ATGCGTACGTAGCTAGCTAGCTA",  # 23 bp
        "ACGTACGTACGT" * 200,  # 2,400 bp (~400 6-mers -> pooled to 128)
        "TGCATGCA" * 10,  # 80 bp
    ]
    embs = enc.encode_sequences(seqs, max_vecs=128, max_tokens_per_batch=4096)
    assert len(embs) == 3
    assert embs[0].shape[1] == 1024 and embs[0].shape[0] <= 128
    assert embs[1].shape == (128, 1024)
    assert embs[2].shape[1] == 1024 and embs[2].shape[0] <= 128
    for e in embs:
        assert e.dtype == torch.bfloat16 and torch.isfinite(e).all()
        assert e.float().std().item() > 1e-2


def test_feature_bank_ragged_roundtrip_core_and_phase2(tmp_path: Path):
    seqs_core = ["MKTLLLTLVVV", "ACDEFGHIKLMNPQRSTVWY"]
    embs_core = [
        torch.randn(11, 1152, dtype=torch.bfloat16),
        torch.randn(20, 1152, dtype=torch.bfloat16),
    ]
    hashes_core = [seq_sha256("aa", s) for s in seqs_core]
    write_feature_shard(
        tmp_path,
        "aa",
        0,
        tier_subdir="core",
        seq_hashes=hashes_core,
        embeddings=embs_core,
        raw_lens=[len(s) for s in seqs_core],
        tiers=["core", "core"],
        sources=["bioreason_pro_sft", "tdc_dti"],
    )

    seqs_p2 = ["GGGGAAAACCCC"]
    embs_p2 = [torch.randn(12, 1152, dtype=torch.bfloat16)]
    hashes_p2 = [seq_sha256("aa", s) for s in seqs_p2]
    write_feature_shard(
        tmp_path,
        "aa",
        0,
        tier_subdir="phase2",
        seq_hashes=hashes_p2,
        embeddings=embs_p2,
        raw_lens=[len(s) for s in seqs_p2],
        tiers=["phase2"],
        sources=["uniprot_sprot"],
    )

    reader = FeatureBankReader(tmp_path, "aa")
    assert len(reader) == 3
    assert torch.equal(reader.get_by_sequence("mktllltlvvv*"), embs_core[0])
    assert torch.equal(reader.get_by_hash(hashes_core[1]), embs_core[1])
    assert torch.equal(reader.get_by_sequence("GGGGAAAACCCC"), embs_p2[0])
