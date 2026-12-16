"""
Single source of truth for Tumbleweed-X's extended vocabulary layout (248,320 -> 254,080).

Layout (contiguous, padded to a multiple of 128 = 1985 * 128):
  0       .. 248,319 : Original Qwen4 vocabulary (100% untouched)
  248,320 .. 248,351 : 32 Bio Control & Modality Special Tokens
  248,352 .. 252,447 : 4,096 DNA 6-mers (A=0, C=1, G=2, T=3 lexicographic)
  252,448 .. 253,811 : 1,364 DNA 1..5-mer tail tokens (4 + 16 + 64 + 256 + 1024)
  253,812 .. 253,827 : 16 DNA IUPAC ambiguous bases & special symbols (N, R, ..., U, -, oov)
  253,828 .. 253,859 : 32 Single-residue Amino Acid (AA) tokens (20 canonical + U,O,B,Z,X,*,-,oov)
  253,860 .. 254,019 : 160 Lossless atom/bracket/bond/ring SMILES tokens
  254,020 .. 254,079 : 60 Hardware-alignment padding slots
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Fixed boundary constants
# ---------------------------------------------------------------------------
QWEN4_BASE_VOCAB_SIZE: int = 248_320
EXTENDED_VOCAB_SIZE: int = 254_080  # 1985 * 128 (+5,760 tokens)

BIO_SPECIAL_OFFSET: int = 248_320
BIO_SPECIAL_COUNT: int = 32

DNA_6MER_OFFSET: int = 248_352
DNA_6MER_COUNT: int = 4_096  # 4^6

DNA_TAIL_OFFSET: int = 252_448
DNA_TAIL_COUNT: int = 1_364  # 4^1 + 4^2 + 4^3 + 4^4 + 4^5

DNA_IUPAC_OFFSET: int = 253_812
DNA_IUPAC_COUNT: int = 16

AA_OFFSET: int = 253_828
AA_COUNT: int = 32

MOL_OFFSET: int = 253_860
MOL_COUNT: int = 160

PAD_RESERVED_OFFSET: int = 254_020
PAD_RESERVED_COUNT: int = 60

assert PAD_RESERVED_OFFSET + PAD_RESERVED_COUNT == EXTENDED_VOCAB_SIZE
assert EXTENDED_VOCAB_SIZE % 128 == 0

# Modality IDs used for Bio-Engram salted hashing
MODALITY_TEXT: int = 0
MODALITY_DNA: int = 1
MODALITY_AA: int = 2
MODALITY_MOL: int = 3

# ---------------------------------------------------------------------------
# 32 Bio Control & Modality Special Tokens (248,320 .. 248,351)
# ---------------------------------------------------------------------------
BIO_SPECIAL_TOKENS: tuple[str, ...] = (
    # DNA modality (5)
    "<|dna_start|>",       # 248320
    "<|dna_end|>",         # 248321
    "<|dna_feat_start|>",  # 248322
    "<|dna_feat_end|>",    # 248323
    "<|dna_pad|>",         # 248324
    # AA / Protein modality (5)
    "<|aa_start|>",        # 248325
    "<|aa_end|>",          # 248326
    "<|aa_feat_start|>",   # 248327
    "<|aa_feat_end|>",     # 248328
    "<|aa_pad|>",          # 248329
    # Small-molecule SMILES modality (5)
    "<|mol_start|>",       # 248330
    "<|mol_end|>",         # 248331
    "<|mol_feat_start|>",  # 248332
    "<|mol_feat_end|>",    # 248333
    "<|mol_pad|>",         # 248334
    # Biological structural & variant anchors (9)
    "<|ref_start|>",       # 248335
    "<|ref_end|>",         # 248336
    "<|alt_start|>",       # 248337
    "<|alt_end|>",         # 248338
    "<|mut_sep|>",         # 248339
    "<|pocket_start|>",    # 248340
    "<|pocket_end|>",      # 248341
    "<|bio_answer_start|>",# 248342
    "<|bio_answer_end|>",  # 248343
    # Reserved for future bio modalities: RNA 2D, scRNA-seq, MS2, etc. (8)
    "<|bio_reserved_0|>",  # 248344
    "<|bio_reserved_1|>",  # 248345
    "<|bio_reserved_2|>",  # 248346
    "<|bio_reserved_3|>",  # 248347
    "<|bio_reserved_4|>",  # 248348
    "<|bio_reserved_5|>",  # 248349
    "<|bio_reserved_6|>",  # 248350
    "<|bio_reserved_7|>",  # 248351
)
assert len(BIO_SPECIAL_TOKENS) == BIO_SPECIAL_COUNT

# Convenient integer IDs for special tokens
DNA_START_ID: int = BIO_SPECIAL_OFFSET + 0
DNA_END_ID: int = BIO_SPECIAL_OFFSET + 1
DNA_FEAT_START_ID: int = BIO_SPECIAL_OFFSET + 2
DNA_FEAT_END_ID: int = BIO_SPECIAL_OFFSET + 3
DNA_PAD_ID: int = BIO_SPECIAL_OFFSET + 4

AA_START_ID: int = BIO_SPECIAL_OFFSET + 5
AA_END_ID: int = BIO_SPECIAL_OFFSET + 6
AA_FEAT_START_ID: int = BIO_SPECIAL_OFFSET + 7
AA_FEAT_END_ID: int = BIO_SPECIAL_OFFSET + 8
AA_PAD_ID: int = BIO_SPECIAL_OFFSET + 9

MOL_START_ID: int = BIO_SPECIAL_OFFSET + 10
MOL_END_ID: int = BIO_SPECIAL_OFFSET + 11
MOL_FEAT_START_ID: int = BIO_SPECIAL_OFFSET + 12
MOL_FEAT_END_ID: int = BIO_SPECIAL_OFFSET + 13
MOL_PAD_ID: int = BIO_SPECIAL_OFFSET + 14

REF_START_ID: int = BIO_SPECIAL_OFFSET + 15
REF_END_ID: int = BIO_SPECIAL_OFFSET + 16
ALT_START_ID: int = BIO_SPECIAL_OFFSET + 17
ALT_END_ID: int = BIO_SPECIAL_OFFSET + 18
MUT_SEP_ID: int = BIO_SPECIAL_OFFSET + 19
POCKET_START_ID: int = BIO_SPECIAL_OFFSET + 20
POCKET_END_ID: int = BIO_SPECIAL_OFFSET + 21
BIO_ANSWER_START_ID: int = BIO_SPECIAL_OFFSET + 22
BIO_ANSWER_END_ID: int = BIO_SPECIAL_OFFSET + 23

# ---------------------------------------------------------------------------
# DNA alphabet tables
# ---------------------------------------------------------------------------
DNA_BASES: tuple[str, ...] = ("A", "C", "G", "T")
DNA_COMPLEMENT: dict[str, str] = {
    "A": "T", "T": "A", "C": "G", "G": "C", "U": "A",
    "R": "Y", "Y": "R", "S": "S", "W": "W", "K": "M", "M": "K",
    "B": "V", "V": "B", "D": "H", "H": "D", "N": "N", "-": "-",
}

# 16 DNA IUPAC & extension symbols (253,812 .. 253,827)
DNA_IUPAC_SYMBOLS: tuple[str, ...] = (
    "N", "R", "Y", "S", "W", "K", "M", "B", "D", "H", "V",
    "U", "-", "oov", "reserved_0", "reserved_1",
)
assert len(DNA_IUPAC_SYMBOLS) == DNA_IUPAC_COUNT

# ---------------------------------------------------------------------------
# Amino Acid (AA) single-residue table (32 slots: 253,828 .. 253,859)
# ---------------------------------------------------------------------------
AA_SYMBOLS: tuple[str, ...] = (
    # 20 canonical amino acids
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
    # 6 extended / ambiguous / stop symbols + gap + oov
    "U", "O", "B", "Z", "X", "*", "-", "oov",
    # 4 reserved
    "reserved_0", "reserved_1", "reserved_2", "reserved_3",
)
assert len(AA_SYMBOLS) == AA_COUNT

# Murphy-10 / physicochemical reduced alphabet classes for Bio-Engram second hash head:
# 0: hydrophobic aliphatic (A, V, I, L, M)
# 1: aromatic (F, W, Y)
# 2: polar uncharged (S, T, N, Q)
# 3: positive charged (K, R, H, O)
# 4: negative charged (D, E)
# 5: special structural (G, P, C, U)
# 6: ambiguous / stop / other (B, Z, X, *, -)
AA_REDUCED_CLASS: dict[str, int] = {
    "A": 0, "V": 0, "I": 0, "L": 0, "M": 0,
    "F": 1, "W": 1, "Y": 1,
    "S": 2, "T": 2, "N": 2, "Q": 2,
    "K": 3, "R": 3, "H": 3, "O": 3,
    "D": 4, "E": 4,
    "G": 5, "P": 5, "C": 5, "U": 5,
    "B": 6, "Z": 6, "X": 6, "*": 6, "-": 6,
}

# ---------------------------------------------------------------------------
# Lossless Atom-Level SMILES Vocabulary (160 slots: 253,860 .. 254,019)
# Includes bracket delimiters `[` and `]` + digits + common elements so ANY
# exotic bracket atom like `[195Pt+2]` decomposes losslessly without OOV!
# ---------------------------------------------------------------------------
_MOL_CORE_SYMBOLS: tuple[str, ...] = (
    # Organic subset & aromatic atoms (17)
    "C", "c", "N", "n", "O", "o", "S", "s", "P", "p", "F", "Cl", "Br", "I", "B", "b", "H",
    # Bonds, branches, stereo, charge, brackets, disconnect (15)
    "-", "=", "#", "$", ":", "/", "\\", ".", "(", ")", "[", "]", "@", "@@", "+",
    # Ring closure digits & double-digit rings (21)
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "%10", "%11", "%12", "%13", "%14", "%15", "%16", "%17", "%18", "%19", "%20",
    # Top medicinal-chemistry bracket atoms: chiral, H-count, charged, hetero (56)
    "[C@H]", "[C@@H]", "[C@]", "[C@@]", "[CH]", "[CH2]", "[CH3]", "[CH-]", "[CH2-]", "[cH-]",
    "[nH]", "[nH+]", "[n+]", "[n-]", "[N+]", "[N-]", "[NH+]", "[NH2+]", "[NH3+]", "[NH-]", "[NH4+]",
    "[NH]", "[NH2]", "[N@+]", "[N@@+]", "[N@]", "[N@@]",
    "[O-]", "[OH+]", "[O+]", "[OH-]", "[OH2+]",
    "[S+]", "[S-]", "[S@]", "[S@@]", "[S@+]", "[S@@+]", "[SH]", "[s+]",
    "[P+]", "[P-]", "[P@]", "[P@@]", "[PH]", "[PH+]",
    "[B-]", "[BH-]", "[BH2-]", "[BH3-]", "[BH]",
    "[F-]", "[Cl-]", "[Br-]", "[I-]", "[I+]",
    # Common metalloids, salts, counterions, coordination & PET isotopes (30)
    "[Si]", "[SiH]", "[SiH2]", "[SiH3]", "[Se]", "[SeH]", "[se]", "[Te]", "[As]", "[As+]",
    "[Na+]", "[K+]", "[Li+]", "[Ca+2]", "[Mg+2]", "[Zn+2]", "[Fe+2]", "[Fe+3]", "[Cu+2]", "[Cu+]",
    "[Pt]", "[Pt+2]", "[Al+3]", "[Ag+]", "[Gd+3]",
    "[2H]", "[3H]", "[13C]", "[14C]", "[18F]",
    # Fallback element symbols for lossless decomposition inside `[...]` (18)
    "Si", "Se", "Te", "As", "Na", "K", "Li", "Ca", "Mg", "Zn",
    "Fe", "Cu", "Pt", "Al", "Ag", "Gd", "Au", "Ru",
    # Extra fallback letters & oov (3) -> total exactly 160
    "%", "oov", "reserved_0",
)
assert len(_MOL_CORE_SYMBOLS) == MOL_COUNT, f"Expected {MOL_COUNT}, got {len(_MOL_CORE_SYMBOLS)}"
assert len(set(_MOL_CORE_SYMBOLS)) == MOL_COUNT, "Duplicate symbols in _MOL_CORE_SYMBOLS"

MOL_SYMBOLS: tuple[str, ...] = _MOL_CORE_SYMBOLS


def dna_revcomp(seq: str) -> str:
    """Return the reverse complement of an uppercase DNA/IUPAC sequence."""
    return "".join(DNA_COMPLEMENT.get(ch, "N") for ch in reversed(seq.upper()))


@dataclass(frozen=True)
class BioVocabSpec:
    """Immutable bidirectional mapping for all 5,760 added bio tokens (248,320..254,079)."""

    id_to_token: dict[int, str]
    token_to_id: dict[str, int]
    # Modality-specific payload -> token_id lookup tables
    dna_6mer_to_id: dict[str, int]
    dna_tail_to_id: dict[str, int]
    dna_iupac_to_id: dict[str, int]
    aa_to_id: dict[str, int]
    mol_to_id: dict[str, int]
    # Token ID -> decoded raw sequence surface text (for lossless decode)
    id_to_surface: dict[int, str]
    # Exact O(1) reverse-complement ID map for DNA 6-mers (index 0..4095 -> revcomp token_id)
    dna_6mer_rc_ids: tuple[int, ...]
    # Reduced-alphabet class map for AA tokens (index 0..31 -> class 0..6)
    aa_reduced_classes: tuple[int, ...]

    @property
    def base_vocab_size(self) -> int:
        return QWEN4_BASE_VOCAB_SIZE

    @property
    def extended_vocab_size(self) -> int:
        return EXTENDED_VOCAB_SIZE

    @property
    def num_added_tokens(self) -> int:
        return EXTENDED_VOCAB_SIZE - QWEN4_BASE_VOCAB_SIZE


_CACHED_SPEC: BioVocabSpec | None = None


def get_default_bio_vocab_spec() -> BioVocabSpec:
    """Build (and cache) the exact 5,760-token Tumbleweed-X bio vocabulary specification."""
    global _CACHED_SPEC
    if _CACHED_SPEC is not None:
        return _CACHED_SPEC

    id_to_token: dict[int, str] = {}
    id_to_surface: dict[int, str] = {}
    dna_6mer_to_id: dict[str, int] = {}
    dna_tail_to_id: dict[str, int] = {}
    dna_iupac_to_id: dict[str, int] = {}
    aa_to_id: dict[str, int] = {}
    mol_to_id: dict[str, int] = {}

    # 1. Bio Special Tokens (248,320 .. 248,351)
    for i, tok in enumerate(BIO_SPECIAL_TOKENS):
        tid = BIO_SPECIAL_OFFSET + i
        id_to_token[tid] = tok
        id_to_surface[tid] = tok

    # 2. DNA 6-mers (248,352 .. 252,447), lexicographic A=0, C=1, G=2, T=3
    for i, tup in enumerate(itertools.product(DNA_BASES, repeat=6)):
        kmer = "".join(tup)
        tid = DNA_6MER_OFFSET + i
        tok = f"<|dna:{kmer}|>"
        id_to_token[tid] = tok
        id_to_surface[tid] = kmer
        dna_6mer_to_id[kmer] = tid

    # Precompute exact reverse-complement lookup table for all 4,096 6-mers
    rc_ids: list[int] = []
    for i, tup in enumerate(itertools.product(DNA_BASES, repeat=6)):
        kmer = "".join(tup)
        rc_ids.append(dna_6mer_to_id[dna_revcomp(kmer)])

    # 3. DNA 1..5-mer tails (252,448 .. 253,811)
    cursor = DNA_TAIL_OFFSET
    for k in range(1, 6):
        for tup in itertools.product(DNA_BASES, repeat=k):
            kmer = "".join(tup)
            tok = f"<|dna:{kmer}|>"
            id_to_token[cursor] = tok
            id_to_surface[cursor] = kmer
            dna_tail_to_id[kmer] = cursor
            cursor += 1
    assert cursor == DNA_IUPAC_OFFSET

    # 4. DNA IUPAC & special symbols (253,812 .. 253,827)
    for i, sym in enumerate(DNA_IUPAC_SYMBOLS):
        tid = DNA_IUPAC_OFFSET + i
        tok = f"<|dna:{sym}|>"
        id_to_token[tid] = tok
        id_to_surface[tid] = sym if len(sym) == 1 else ""
        dna_iupac_to_id[sym] = tid

    # 5. Single-residue AA tokens (253,828 .. 253,859)
    aa_classes: list[int] = []
    for i, sym in enumerate(AA_SYMBOLS):
        tid = AA_OFFSET + i
        tok = f"<|aa:{sym}|>"
        id_to_token[tid] = tok
        id_to_surface[tid] = sym if len(sym) == 1 else ""
        aa_to_id[sym] = tid
        aa_classes.append(AA_REDUCED_CLASS.get(sym, 6))

    # 6. Atom-level SMILES tokens (253,860 .. 254,019)
    for i, sym in enumerate(MOL_SYMBOLS):
        tid = MOL_OFFSET + i
        tok = f"<|mol:{sym}|>"
        id_to_token[tid] = tok
        id_to_surface[tid] = "" if sym in ("oov", "reserved_0") else sym
        mol_to_id[sym] = tid

    # 7. Hardware-alignment padding slots (254,020 .. 254,079)
    for i in range(PAD_RESERVED_COUNT):
        tid = PAD_RESERVED_OFFSET + i
        tok = f"<|bio_pad_reserved_{i}|>"
        id_to_token[tid] = tok
        id_to_surface[tid] = ""

    # Sanity invariants: strictly contiguous 248,320 .. 254,079 with unique token strings
    assert len(id_to_token) == EXTENDED_VOCAB_SIZE - QWEN4_BASE_VOCAB_SIZE
    token_to_id = {tok: tid for tid, tok in id_to_token.items()}
    assert len(token_to_id) == len(id_to_token), "Collision in added bio token strings!"

    _CACHED_SPEC = BioVocabSpec(
        id_to_token=id_to_token,
        token_to_id=token_to_id,
        dna_6mer_to_id=dna_6mer_to_id,
        dna_tail_to_id=dna_tail_to_id,
        dna_iupac_to_id=dna_iupac_to_id,
        aa_to_id=aa_to_id,
        mol_to_id=mol_to_id,
        id_to_surface=id_to_surface,
        dna_6mer_rc_ids=tuple(rc_ids),
        aa_reduced_classes=tuple(aa_classes),
    )
    return _CACHED_SPEC
