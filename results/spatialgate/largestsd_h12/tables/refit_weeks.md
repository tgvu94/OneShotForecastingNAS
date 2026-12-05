# largestsd: the gate of the validation split, per week of the test split

Form cell, 28 epochs, fit on every validation window; in each group the composite takes the 25 % of its cells with the highest predicted gain; mean of 3 seeds.  First 2 weeks minus later weeks: +0.281 (seeds +0.301, +0.271, +0.271); the line of step 2 is 0.10 or more: met.

| windows | count | base MAE | full MAE | gain kept at 0.25 | sd of 3 seeds |
|---|---|---|---|---|---|
| windows_0_671 | 672 | 14.643 | 14.444 | 1.033 | 0.070 |
| windows_672_1343 | 672 | 15.785 | 15.561 | 0.889 | 0.071 |
| windows_1344_2015 | 672 | 16.219 | 15.926 | 0.712 | 0.050 |
| windows_2016_2687 | 672 | 16.559 | 16.115 | 0.629 | 0.043 |
| windows_2688_3359 | 672 | 16.939 | 16.678 | 0.687 | 0.040 |
| windows_3360_4031 | 672 | 23.917 | 22.506 | 0.654 | 0.059 |
| windows_4032_4703 | 672 | 17.939 | 17.749 | 0.800 | 0.052 |
| windows_4704_5375 | 672 | 16.447 | 16.245 | 0.876 | 0.024 |
| windows_5376_6047 | 672 | 15.073 | 14.921 | 0.823 | 0.008 |
| windows_6048_6900 | 853 | 25.349 | 23.764 | 0.597 | 0.041 |
| first_2_weeks | 1344 | 15.214 | 15.003 | 0.956 | 0.054 |
| later_weeks | 5557 | 18.774 | 18.174 | 0.675 | 0.038 |
