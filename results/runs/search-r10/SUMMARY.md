# Round 10: search upgrades (CPU only)

Generated 2026-12-05T21:13:38.898102-08:00. Task set: round-9 held-out (146 size/speed jobs). Checker v3.1; audit = 5,000 fresh v3.1 + 5,000 diff_holdout + 2,000 diff_holdout9 (+ llvm-mca on znver3 and skylake).
Complete: **True** (arms complete: True, audit complete: True).

Arms share seeds, the per-job loop budget, and the worker count; pools are pickled once so no job pays the checker build. `wins` = verified (tests + v3.1 at 5,000 inputs) beats the compiler bar by the round-9 rule (size: smaller; speed: <= 0.9x counted instructions); speed `mca-rule` = verified, llvm-mca better on both CPUs, instructions <= bar. `claims` = either. `confirmed` = claim that also passes the audit; `+mca` = confirmed and llvm-mca better on both CPUs. `new` = confirmed on a (task, goal) that no round-8/9 search win had (confirmed).

Prior round-8/9 search wins that are audit-confirmed: 42 held-out (task, goal) pairs.

## size

| arm | jobs | CPU-h | wins | mca-rule wins | claims | confirmed | confirmed+mca | audit fails | claims/CPU-h | confirmed/CPU-h | +mca/CPU-h | cand/h | new vs r8/r9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 73 | 2.649 | 36 | - | 36 | 36 | - | 0 | 13.592 | 13.592 | - | 49732 | 4 |
| mca | not run (identical to base for size) | | | | | | | | | | | | |
| kc | 73 | 2.679 | 33 | - | 33 | 31 | - | 2 | 12.319 | 11.573 | - | 52068 | 1 |
| big | 73 | 2.833 | 47 | - | 47 | 45 | - | 2 | 16.591 | 15.885 | - | 48221 | 12 |
| all | 73 | 2.848 | 49 | - | 49 | 45 | - | 4 | 17.207 | 15.802 | - | 52614 | 11 |

## speed

| arm | jobs | CPU-h | wins | mca-rule wins | claims | confirmed | confirmed+mca | audit fails | claims/CPU-h | confirmed/CPU-h | +mca/CPU-h | cand/h | new vs r8/r9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 73 | 2.365 | 1 | 3 | 4 | 3 | 2 | 1 | 1.691 | 1.268 | 0.846 | 74485 | 3 |
| mca | 73 | 2.928 | 2 | 12 | 12 | 12 | 12 | 0 | 4.099 | 4.099 | 4.099 | 49702 | 12 |
| kc | 73 | 2.412 | 2 | 2 | 4 | 4 | 2 | 0 | 1.659 | 1.659 | 0.829 | 76801 | 4 |
| big | 73 | 2.32 | 0 | 3 | 3 | 3 | 3 | 0 | 1.293 | 1.293 | 1.293 | 73495 | 3 |
| all | 73 | 2.912 | 2 | 14 | 14 | 14 | 14 | 0 | 4.808 | 4.808 | 4.808 | 52368 | 14 |

## Arm wall clock

- base: 0.431 h wall
- mca: 0.263 h wall
- kc: 0.434 h wall
- big: 0.441 h wall
- all: 0.498 h wall

## Any-arm union (audit-confirmed)

- size: 51 confirmed in at least one arm, 14 of them new vs round 8/9 search (prior confirmed: 39)
- speed: 23 confirmed in at least one arm, 23 of them new vs round 8/9 search (prior confirmed: 3)

## Kill cache: same verdicts, less time

1587 candidates from the base arm's v3.1 checks (87 accepted, 1500 rejected) were checked the old way and with the kill cache (cache learned from earlier rejections in the same sequence).
- verdict mismatches: **0**; cache-rejected candidates: 1357
- time old vs new: 929.5 s vs 733.9 s overall (1.27x); rejected only: 194.5 s vs 73.9 s (2.63x)

## Bigger moves: per-move yield (tried / passed tests / improved on current / proposed to v3.1 / v3.1-accepted)

### big

| move | tried | passed | improved | proposed | accepted |
|---|---:|---:|---:|---:|---:|
| r8 | 170090 | 62575 | 16394 | 14720 | 108 |
| window_delete | 59366 | 3903 | 3423 | 3328 | 4 |
| idiom_xchg | 8991 | 1194 | 706 | 617 | 32 |
| recolor_rename | 6662 | 4922 | 505 | 388 | 6 |
| recolor_swap | 2109 | 1623 | 159 | 100 | 2 |
| pushpop_drop | 638 | 8 | 8 | 1 | 1 |
| sr_lea2 | 264 | 90 | 4 | 4 | 0 |
| jcc_jmp_invert | 87 | 32 | 28 | 24 | 0 |
| jmp_ret | 46 | 3 | 2 | 1 | 0 |
| jmp_next | 31 | 9 | 5 | 3 | 0 |
| idiom_orm1 | 30 | 23 | 3 | 1 | 0 |

### all

| move | tried | passed | improved | proposed | accepted |
|---|---:|---:|---:|---:|---:|
| r8 | 153161 | 44347 | 11358 | 9272 | 157 |
| window_delete | 42938 | 1635 | 1390 | 1240 | 9 |
| idiom_xchg | 8830 | 1926 | 531 | 431 | 40 |
| recolor_rename | 6633 | 4943 | 592 | 483 | 5 |
| recolor_swap | 1717 | 1302 | 87 | 49 | 2 |
| pushpop_drop | 535 | 3 | 3 | 0 | 0 |
| jmp_ret | 380 | 134 | 2 | 1 | 0 |
| sr_lea2 | 235 | 101 | 5 | 5 | 1 |
| jcc_jmp_invert | 80 | 22 | 19 | 13 | 0 |
| jmp_next | 43 | 10 | 5 | 2 | 0 |
| cmp_to_test | 25 | 0 | 0 | 0 | 0 |
| idiom_orm1 | 22 | 13 | 2 | 1 | 1 |

## Notes

- llvm-mca is run on the whole listing as one block (as in the round-8/9 audit), so it prices the static listing, not the dynamic path.
- The mca arm covers speed jobs only; for size jobs its search is identical to base.
- Starts exclude the round-8 search best and the model's best (so each arm must find wins itself); r7 survivors that v3.1 accepts are still starts.
- The verdict of a speed win under the mca arm is judged by both rules; see the mca-rule column.
