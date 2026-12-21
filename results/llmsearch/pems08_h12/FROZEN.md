# FROZEN: results/llmsearch/pems08_h12 — two hand-designed models and 30 architectures of the ISTS search space

The headroom check of the search space of ISTS (Xue et al. 2025; the space comes from AutoST, Li et al. 2022) at PEMS08. Everything
outside the model is the benchst protocol: the loader, the split 60/20/20, the scaler, the optimiser, the schedule of 20 epochs
(patience 5, minimum 8), the zero mask in the loss and in the metrics (`pilot.train_arch --mask-zeros`), h = 12, the MAE loss,
seeds 0 to 2. The ISTS paper uses the split 70/10/20; a reproduction of its numbers needs a root with that split.

- `archs.jsonl`: the records `stid_trueclock` and `staeformer_trueclock` of `results/handdesign/pems08_h12`, then 30
  architectures drawn with no repeat from the 729 of the space (`python -m pilot.ists_space sample --root
  results/llmsearch/pems08_h12 --n 30 --seed 0 --embeds lookup`). The hand designs are first: the seeds 1 and 2 of the first 7
  records then give the two hand designs and 5 architectures.
- An id `ists_abcdef_lookup` gives the cell of each edge in the order (H0,H1), (H0,H2), (H0,H3), (H1,H2), (H1,H3), (H2,H3) of
  the four hidden states: 0 = STP, 1 = STT, 2 = TTS. The output of the graph is H3.
- The input embedding is `lookup`: the rule of `results/llmsearch_embed/pems08_h12/FROZEN.md` gives it
  (`results/llmsearch_embed/compare/EMBED_CHOICE.md`).
- The sizes are those of ISTS at PEMS-08: hidden 64, attention 64 with 8 heads, feed-forward 64, graph order 2, dropout 0.1.
  Every model of the root reads the last 12 steps of the window and the clock of the data (`clock: true`).
- Neither paper has public code. `pilot/ists_space.py` follows their text; `Survey/experiments/llmsearch-plan.md` lists the
  choices that the text does not give.
- Reading: `python -m pilot.llmsearch headroom`. With seed 0 of every record and seeds 1 and 2 of the first 7 records, it reads
  the stop for futility. With the 3 seeds of every record, it reads line H.
- `data/`: a byte copy of `results/benchst/pems08_h12/data`; probe batch sha1 dc5c66763aaac. No proxy is scored in this root.
- Cluster: Nibi, the H100 3g.40gb slice.
- Commands: `JOB_NAME=llm_pems08 TRAIN_EXTRA=--mask-zeros SCORE_PROXIES=0 SEED_SUBSET=7 pilot/submit.sh train
  results/llmsearch/pems08_h12 pems08 12`; then, if the stop does not hold, the same command with `SEED_SUBSET=32`.
