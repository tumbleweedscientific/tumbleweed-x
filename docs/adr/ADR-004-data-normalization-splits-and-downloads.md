# ADR-004: Bio Dataset Normalization, Stratified Splits & Resilient Asset Downloads

- **Status**: Accepted & Verified (22/22 assets = 71.81 GiB downloaded & verified locally)
- **Date**: 2026-12-16
- **Related Code**: [src/tumbleweed/data_phase0.py](../../src/tumbleweed/data_phase0.py), [scripts/download_assets.py](../../scripts/download_assets.py), [scripts/run_download_tmux.sh](../../scripts/run_download_tmux.sh)

---

## Context

Phase 0 and Phase 1 span 22 heterogeneous models and datasets across Hugging Face Hub, PyTDC, UniProt, NCBI ClinVar, and PharmGKB/ClinPGx. Both data curation and asset downloading surfaced multiple non-obvious failure modes that must not recur on Colab, Modal, or future agent sessions.

## Decisions & Pitfalls Resolved

### 1. `FineDNA` Raw Tag Structure & Domain-Ordered Shard Leakage Trap
- **Empirical inspection of `data/datasets/phase0/finedna_mid_1.5b` (168 Parquet shards)**:
  - 100% of sampled rows (8,500/8,500) contain Carbon-X wrapper markup such as `<fungi_species><protein_coding_region><dna>CTCCGGA...</dna>` rather than raw FASTA strings.
  - Sequences contain valid IUPAC ambiguity codes (`K, R, W, Y, M, S, N`) — all mapped cleanly by our 16-token DNA IUPAC block (`253,812..253,827`).
  - **Ordering Trap**: Shards `shard_00000..00167` are written sequentially by taxonomic `source_config` (9 domains: `fungi`, `protozoa`, `plant`, `invertebrate`, `vertebrate_mammalian`, `vertebrate_other`, `mrna`, `mrna_splice`, `prokaryote`). Naively holding out tail shards would put *only* `prokaryote` in validation and starve early training steps of mammalian/mRNA data!
- **Decision (`data_phase0.py`)**:
  - `parse_finedna_record` / `format_dna_for_tumbleweed` converts leading metadata tags into natural text (or strips them for pure DNA eval) and wraps the nucleotide body in `<|dna_start|>...<|dna_end|>`.
  - `build_stratified_splits` peeks `source_config` from each Parquet file's first row group (<0.1s for 168 files), holds out 1 shard **per domain** for validation, and shuffles all remaining training shards deterministically so all 9 domains appear from Step 1.
  - `build_phase0_eval_sets` trims paired forward/reverse-complement sequences to an exact multiple of 6 bp so `fwd` and `revcomp` share exact 6-mer phase alignment, cleanly isolating Group C's Canonical RC Bio-Engram advantage.

### 2. Multi-Shard 57 GB HF Download Stalls (`hf-xet`) & Mirror/Proxy Traps
- **Empirical failures**:
  - Rust `hf-xet` stalled at 1.55 GB (`~701 B/s`) on `Qwen/Qwen4-35B-A3B-FP8`.
  - `hf-mirror.com` yielded `0.03 MB/s` and redirected Xet blobs back to `us.aws.cdn.hf.co`.
  - `cdn-lfs-cn-1.modelscope.cn` timed out on TLS handshake when routed through an overseas proxy.
- **Decision**:
  - Default to official Hugging Face Hub with **`HF_HUB_DISABLE_XET=1`**, `max_workers=4`, and a progress-aware retry loop in `download_hf_model()` (verified ~39 MB/s sustained, finishing 43 GB in 18m19s).
  - Use the same `HF_HUB_DISABLE_XET=1 python scripts/download_assets.py --phase phase0` command on Colab.

### 3. Detached `tmux` Inheriting Ephemeral Proxy / CA Certs
- **Failure**: Spawning detached `tmux` download sessions from an agent shell inherited ephemeral `HTTPS_PROXY` / `SSL_CERT_FILE=/tmp/proxy_cert_*.pem` environment variables that expired after the parent command exited, crashing Python `httpcore`/`ssl` with `FileNotFoundError`.
- **Decision**: Both `_sanitize_runtime_env()` in `scripts/download_assets.py` and `scripts/run_download_tmux.sh` explicitly verify that `SSL_CERT_FILE` / `REQUESTS_CA_BUNDLE` exist on disk (unsetting dangling `/tmp/proxy_cert_*.pem` paths) before any network call.

### 4. `PyTDC` Dependency Conflicts & `ftp.uniprot.org` Timeouts
- **`PyTDC` trap**: `PyTDC` pins `numpy==1.26.4` and uses deprecated `pkg_resources`, which crashes on modern `setuptools>=81` and `pyarrow>=19` (NumPy 2.0 ABI).
  - **Fix**: Run TDC extraction in an isolated ephemeral environment via `uv run --python 3.11 --with "setuptools<81" --with PyTDC --with "pyarrow<19"`, exporting clean Parquet files (`data/datasets/phase1/tdc/*.parquet`) readable by our main Python 3.12 / NumPy 2.x `.venv`.
- **`ftp.uniprot.org` trap**: Direct FTP/HTTP on `ftp.uniprot.org` timed out intermittently.
  - **Fix**: Prioritize EBI (`https://ftp.ebi.ac.uk/pub/databases/uniprot/...`) and Expasy HTTPS mirrors first in `task_uniprot_sprot`.
