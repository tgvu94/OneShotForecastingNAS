# FROZEN: results/llmsearch_embed/pems08_h12 — the choice of the input embedding of the ISTS search space

Four architectures of the ISTS search space (Xue et al. 2025), each with two input embeddings, at PEMS08 under the benchst
protocol (the loader, the split 60/20/20, the scaler, the optimiser, 20 epochs with patience 5 and minimum 8, the zero mask,
h = 12, the MAE loss), seed 0. The ISTS paper does not describe its embedding.

- `autost`: the embedding of AutoST (Li et al. 2022, supplement A), the source of the search space: a convolution along time on
  the value, a fixed sinusoidal position, a node embedding, a linear layer on the minute, the hour and the day of the week.
- `lookup`: a linear layer on the value, a learned position, a node embedding, one embedding of the time of day (1,440 levels)
  and one of the day of the week, as STID and STAEformer use.
- `archs.jsonl`: the first 4 of the 30 architectures of `python -m pilot.ists_space sample --n 30 --seed 0`, each in both
  embeddings (`python -m pilot.ists_space sample --root results/llmsearch_embed/pems08_h12 --n 30 --first 4 --embeds autost,lookup`).
- Rule, fixed before the runs: the root `results/llmsearch/pems08_h12` uses `lookup` only if its mean validation MAE over the
  4 architectures is lower than that of `autost`; otherwise it uses `autost`.
- `data/`: a byte copy of `results/benchst/pems08_h12/data`; probe batch sha1 dc5c66763aaac. No proxy is scored in this root.
- Cluster: Nibi, the H100 3g.40gb slice.
- Command: `JOB_NAME=llm_embed_pems08 TRAIN_EXTRA=--mask-zeros SCORE_PROXIES=0 SEED_SUBSET=0 pilot/submit.sh train
  results/llmsearch_embed/pems08_h12 pems08 12`.
