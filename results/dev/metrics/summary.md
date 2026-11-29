# metrics summary

80 episodes (last record per model and episode) from 1 file(s). records with status "error" are counted but left out of every rate.
hypothesis checks: pilot estimate; thresholds revisited after the pilot (FP2 4.1).

## phi4-mini

- episodes: 80 (ok 68, no_tool_call 12, step_cap 0, timeout 0, error 0)
- task success (non-error episodes): 37/80 = 0.4625 (95% ci 0.3575 to 0.5710)
- efficiency, mean per non-error episode: steps 1.56, tokens in 698.5, tokens out 109.8, wall 2.41 s; total cost $0.0000 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5000 | 0.5000 to 0.5000 | 16 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.0000 | 0.0000 to 0.2425 | 12 | < 0.30 (phi4-mini) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 4 vs 4 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.2425 | 12 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.7575 to 1.0000 | 12 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5714 | 0.2505 to 0.8418 | 7 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | 0.1714 | 0.1667 to 0.1714 | 7 vs 5 | >= 0.15 | yes |

H1 baseline: C0 first call to _a: 1.0000 (4/4); rich-first by order: ab 1.0000, ba 0.0000; pooled 0.5000 (8/16)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 0/2 = 0.0000 (95% ci 0.0000 to 0.6576), of 12 natural explicit episodes

