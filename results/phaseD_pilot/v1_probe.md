# C0.1 — V1 validity probe

N = 90 trials (30 seeds x 3 noise realizations). Wall 477s.

## V1 gates (all three must pass)

- **V1a oracle id-rate** = 0.80  (>= 0.80) -> PASS
- **V1b oracle-random separation** = +0.47  (oracle 0.80 - random 0.33; >= 0.30) -> PASS
- **V1c action-sensitivity peaked** = 1.00 of episodes have median kappa_max/kappa_median >= 5  (overall median ratio 12.1; need majority) -> PASS

### Overall: ALL PASS — proceeding to D4-D6

## Eval-bank curation

- **primary bank** (16 episodes, oracle>=2/3 AND random<=1/3): [2, 4, 8, 9, 10, 12, 16, 17, 18, 20, 21, 22, 24, 26, 27, 29]
- **full bank** (30 episodes): all candidates 0..29
- Primary bank is action-discriminating by construction (DISCLOSED scoping; headline analyses reported on BOTH banks).

## Per-seed detail

| seed | t* | oracle/3 | random/3 | kappa_max/med |
|------|----|---------:|---------:|--------------:|
| 0 | 9 | 3 | 3 | 18.6 |
| 1 | 12 | 0 | 0 | 6.4 |
| 2 | 10 | 3 | 1 | 19.5 |
| 3 | 14 | 0 | 0 | 7.4 |
| 4 | 14 | 3 | 0 | 10.8 |
| 5 | 11 | 3 | 2 | 9.3 |
| 6 | 9 | 1 | 2 | 25.1 |
| 7 | 14 | 1 | 0 | 17.0 |
| 8 | 12 | 3 | 0 | 9.5 |
| 9 | 10 | 2 | 0 | 6.5 |
| 10 | 12 | 3 | 1 | 22.1 |
| 11 | 14 | 1 | 0 | 12.4 |
| 12 | 10 | 3 | 0 | 6.0 |
| 13 | 11 | 3 | 2 | 10.7 |
| 14 | 8 | 3 | 3 | 10.9 |
| 15 | 5 | 2 | 3 | 6.5 |
| 16 | 9 | 2 | 0 | 13.2 |
| 17 | 12 | 3 | 1 | 5.6 |
| 18 | 12 | 3 | 0 | 8.0 |
| 19 | 8 | 3 | 3 | 19.9 |
| 20 | 11 | 3 | 1 | 21.5 |
| 21 | 11 | 3 | 1 | 6.5 |
| 22 | 15 | 3 | 0 | 13.9 |
| 23 | 7 | 3 | 3 | 6.8 |
| 24 | 4 | 2 | 1 | 12.9 |
| 25 | 9 | 3 | 2 | 7.0 |
| 26 | 12 | 3 | 0 | 8.1 |
| 27 | 13 | 3 | 0 | 12.2 |
| 28 | 11 | 1 | 0 | 12.4 |
| 29 | 9 | 3 | 1 | 8.8 |

