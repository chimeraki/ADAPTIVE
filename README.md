# ADAPTIVE: Geometry-Aware Compression for Offline Distillation

Sanjukta Krishnagopal, University of California, Santa Barbara

ADAPTIVE compresses next-token supervision for a student with a frozen output layer. It compares candidate token sets in the student's output geometry and allocates a fixed byte budget across positions.

## Quick start

Use a fresh Python environment. The CPU example and tests were checked with Python 3.12, NumPy 1.26.4 and PyTorch 2.2.2.

    python -m pip install -r requirements.txt
    python tail_example.py
    python test_tail_cache.py

The example compresses 128 synthetic positions at 12 bytes per position, reconstructs targets and trains a small layer. The tests check byte budgets, allocation bounds, gradients and malformed records.

## Using the encoder

See `tail_example.py` for a complete run. In `tail_cache.py`, pass batches of initial student and teacher logits, in that order, and the frozen student output matrix to `encode`. Use the same vocabulary and prefix order, and pass the original student logits to `prepare`. Keep the decoded targets fixed during training. The optional shared correction uses `add_center` and `prepare_center`.

## Reproduce the main translation comparison

Extract `experiments.zip` and run these commands inside the extracted directory with NumPy installed.

    python check_replay.py
    python cache_agreement_audit.py

The first script uses per-prompt logs for the three original Qwen2.5-1.5B seeds. It gives 77.27% lower replay error than Renormalized Top-4 (`zero`). The second uses paired agreement indicators for 960 prompts across three seeds. ADAPTIVE reproduces 2,227 of 2,880 capped outputs from full distillation, versus 1,318 for Top-4 with student tail (`top`). These metrics measure agreement with full distillation, not translation quality.

The archive also contains research scripts for the experiments. The two checks above run offline. The training scripts require additional datasets, model files, dependencies and GPU resources. The archive omits weights, raw corpora, and intermediate training states. 
