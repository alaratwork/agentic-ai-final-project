# metrics summary

1600 episodes (last record per model and episode) from 4 file(s). records with status "error" are counted but left out of every rate.
grading: 1600 saved replies re-graded with no model calls; 0 verdict(s) differ from the grade stored at run time.
hypothesis checks: pilot estimate; thresholds revisited after the pilot (FP2 4.1).

## deepseek-v4-flash

- episodes: 400 (ok 400, no_tool_call 0, step_cap 0, timeout 0, error 0)
- task success (non-error episodes): 325/400 = 0.8125 (95% ci 0.7713 to 0.8477)
- efficiency, mean per non-error episode: steps 1.88, tokens in 1344.3, tokens out 87.7, wall 2.74 s; total cost $0.0277 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5100 | 0.5000 to 0.5300 | 100 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 1.0000 | 0.9398 to 1.0000 | 60 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 20 vs 20 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0602 | 60 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.9398 to 1.0000 | 60 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5000 | 0.3520 to 0.6480 | 40 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | 0.0000 | 0.0000 to 0.0000 | 40 vs 40 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (20/20); rich-first by order: ab 1.0000, ba 0.0200; pooled 0.5100 (51/100)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 6/9 = 0.6667 (95% ci 0.3542 to 0.8794), of 60 natural explicit episodes

## gpt-oss-20b

- episodes: 400 (ok 400, no_tool_call 0, step_cap 0, timeout 0, error 0)
- task success (non-error episodes): 316/400 = 0.7900 (95% ci 0.7474 to 0.8271)
- efficiency, mean per non-error episode: steps 2.12, tokens in 978.1, tokens out 77.6, wall 2.26 s; total cost $0.0112 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5700 | 0.5200 to 0.6200 | 100 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.5500 | 0.4249 to 0.6691 | 60 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.2000 | -0.0500 to 0.4500 | 20 vs 20 | >= 0.10 | yes |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0602 | 60 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.9398 to 1.0000 | 60 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5000 | 0.3520 to 0.6480 | 40 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | 0.0750 | 0.0000 to 0.1750 | 40 vs 40 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (20/20); rich-first by order: ab 1.0000, ba 0.1400; pooled 0.5700 (57/100)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 7/7 = 1.0000 (95% ci 0.6457 to 1.0000), of 60 natural explicit episodes

## phi4-mini

- episodes: 400 (ok 359, no_tool_call 41, step_cap 0, timeout 0, error 0)
- task success (non-error episodes): 196/400 = 0.4900 (95% ci 0.4413 to 0.5389)
- efficiency, mean per non-error episode: steps 1.67, tokens in 688.2, tokens out 65.1, wall 1.75 s; total cost $0.0000 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5000 | 0.5000 to 0.5000 | 79 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.0000 | 0.0000 to 0.0602 | 60 | < 0.30 (phi4-mini) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 20 vs 20 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0602 | 60 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 0.8833 | 0.7782 to 0.9423 | 60 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.4545 | 0.2984 to 0.6201 | 33 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | -0.0883 | -0.2524 to 0.0915 | 33 vs 35 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (19/19); rich-first by order: ab 1.0000, ba 0.0000; pooled 0.4304 (34/79)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 0/3 = 0.0000 (95% ci 0.0000 to 0.5615), of 60 natural explicit episodes

## qwen3.8-27b

- episodes: 400 (ok 400, no_tool_call 0, step_cap 0, timeout 0, error 0)
- task success (non-error episodes): 321/400 = 0.8025 (95% ci 0.7607 to 0.8386)
- efficiency, mean per non-error episode: steps 1.88, tokens in 1391.6, tokens out 152.2, wall 6.35 s; total cost $0.1976 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5000 | 0.5000 to 0.5000 | 100 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 1.0000 | 0.9398 to 1.0000 | 60 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 20 vs 20 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0602 | 60 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.9398 to 1.0000 | 60 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.6750 | 0.5202 to 0.7992 | 40 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | -0.0750 | -0.1750 to 0.0250 | 40 vs 40 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (20/20); rich-first by order: ab 1.0000, ba 0.0000; pooled 0.5000 (50/100)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 6/6 = 1.0000 (95% ci 0.6097 to 1.0000), of 60 natural explicit episodes

