# The input embedding of the ISTS search space at PEMS08-12: lookup

Root `results/llmsearch_embed/pems08_h12`, seed 0, 4 architectures. MAE in the unit of the normalised data. Rule: `lookup` only if its mean validation MAE is lower than that of `autost`.

| Cells | val autost | val lookup | test autost | test lookup | seconds autost | seconds lookup |
|---|---|---|---|---|---|---|
| STT,STT,TTS,STT,TTS,STT | 0.1710 | 0.1727 | 0.1659 | 0.1677 | 648 | 658 |
| STT,TTS,STP,TTS,TTS,STT | 0.1718 | 0.1711 | 0.1667 | 0.1667 | 727 | 646 |
| STP,STP,STT,STT,STT,TTS | 0.1702 | 0.1700 | 0.1649 | 0.1652 | 657 | 695 |
| STT,STP,STP,TTS,STT,STT | 0.1706 | 0.1692 | 0.1654 | 0.1650 | 663 | 668 |
| **mean** | 0.1709 | 0.1707 | 0.1657 | 0.1662 | 674 | 667 |

Runs: 8, 1.49 GPU-hours of training on ['NVIDIA H100 80GB HBM3 MIG 3g.40gb']; fork commits ['23526cd', '46a34aa', 'fd1f527'].
