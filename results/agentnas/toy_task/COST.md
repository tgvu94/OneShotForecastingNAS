# Cost of the AgentNAS run under `results/agentnas/toy_task`

Prices in dollars for one million tokens (input, output): `claude-sonnet-4-6` (3.0, 15.0).

| Step | Agent | Calls | Input tokens | Output tokens | Dollars |
|---|---|---|---|---|---|
| LLM refinement | executor | 6 | 12659 | 5107 | 0.11 |
| LLM refinement | explorer | 4 | 6634 | 1437 | 0.04 |
| LLM refinement | planner | 11 | 51384 | 6145 | 0.25 |
| all | all | 21 | 70677 | 12689 | 0.40 |

| Step | Kind of training | Status | Trainings | GPU-seconds | GPU-hours |
|---|---|---|---|---|---|
| LLM refinement | proxy | success | 5 | 44 | 0.01 |
| LLM refinement | test_final | success | 5 | 151 | 0.04 |
| LLM refinement | val_final | success | 5 | 131 | 0.04 |
| all | all | all | 15 | 327 | 0.09 |

Proposals with no valid code after the retries of the code writer: 0.
