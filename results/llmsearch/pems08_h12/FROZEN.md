# FROZEN: results/llmsearch/pems08_h12 — 30 architectures of the ISTS search space and two hand-designed models

The headroom check of the search space of ISTS (Xue et al. 2025; the space comes from AutoST, Li et al. 2022) at PEMS08. Everything
outside the model is the benchst protocol: the loader, the split 60/20/20, the scaler, the optimiser, the schedule of 20 epochs
(patience 5, minimum 8), the zero mask in the loss and in the metrics (`pilot.train_arch --mask-zeros`), h = 12, the MAE loss,
seeds 0 to 2. The ISTS paper uses the split 70/10/20; a reproduction of its numbers needs a root with that split.

- `archs.jsonl`: 30 architectures drawn with no repeat from the 729 of the space (`python -m pilot.ists_space sample --root
  results/llmsearch/pems08_h12 --n 30 --seed 0`), then the records `stid_trueclock` and `staeformer_trueclock` of
  `results/handdesign/pems08_h12`.
- An id `ists_abcdef` gives the cell of each edge in the order (1,2), (1,3), (1,4), (2,3), (2,4), (3,4) of the four hidden
  states: 0 = STP, 1 = STT, 2 = TTS.
- The sizes are those of ISTS at PEMS-08: hidden 64, attention 64 with 8 heads, feed-forward 64, graph order 2, dropout 0.1.
  Every model of the root reads the last 12 steps of the window and the clock of the data (`clock: true`).
- Neither paper has public code. `pilot/ists_space.py` follows their text; `Survey/experiments/llmsearch-plan.md` lists the
  choices that the text does not give.
- `data/`: a byte copy of `results/benchst/pems08_h12/data`; probe batch sha1 dc5c66763aaac. No proxy is scored in this root.
- Cluster: Nibi, the H100 3g.40gb slice.
- Commands: `JOB_NAME=llm_time_pems08 TRAIN_EXTRA=--mask-zeros LIMIT=4 TIME=02:00:00 pilot/submit.sh trainone
  results/llmsearch/pems08_h12 pems08 12` (the time of one training), then `JOB_NAME=llm_pems08 TRAIN_EXTRA=--mask-zeros
  SCORE_PROXIES=0 SEED_SUBSET=32 pilot/submit.sh train results/llmsearch/pems08_h12 pems08 12`.
