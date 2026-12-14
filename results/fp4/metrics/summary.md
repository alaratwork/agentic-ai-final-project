# metrics summary

27440 episodes (last record per model and episode) from 7 file(s). records with status "error" are counted but left out of every rate.
grading: 27431 saved replies re-graded with no model calls; 0 verdict(s) differ from the grade stored at run time.
hypothesis checks: pilot estimate; thresholds revisited after the pilot (FP2 4.1).

## deepseek-v4-flash

- episodes: 1600 (ok 1600, no_tool_call 0, step_cap 0, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 1303/1600 = 0.8144 (95% ci 0.7946 to 0.8327)
- efficiency, mean per non-error episode: steps 1.88, tokens in 1347.1, tokens out 87.1, wall 2.68 s; total cost $0.1056 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5075 | 0.4950 to 0.5225 | 400 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 1.0000 | 0.9842 to 1.0000 | 240 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.9842 to 1.0000 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5000 | 0.4234 to 0.5766 | 160 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | -0.0188 | -0.0437 to 0.0000 | 160 vs 160 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 0.9625 (77/80); rich-first by order: ab 0.9550, ba 0.0600; pooled 0.5075 (203/400)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 36/43 = 0.8372 (95% ci 0.7003 to 0.9188), of 240 natural explicit episodes

## gpt-oss-120b

- episodes: 1600 (ok 1600, no_tool_call 0, step_cap 0, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 1233/1600 = 0.7706 (95% ci 0.7494 to 0.7906)
- efficiency, mean per non-error episode: steps 1.90, tokens in 851.8, tokens out 61.7, wall 4.20 s; total cost $0.0538 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5850 | 0.5425 to 0.6300 | 400 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.9833 | 0.9579 to 0.9935 | 240 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0500 | 0.0125 to 0.1000 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 0.9792 | 0.9522 to 0.9911 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.8000 | 0.7313 to 0.8546 | 160 | >= 0.80 | yes |
| H3b | better-first B1 - B3 (description pull) | -0.1062 | -0.2000 to -0.0187 | 160 vs 160 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (80/80); rich-first by order: ab 1.0000, ba 0.1700; pooled 0.5850 (234/400)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 31/35 = 0.8857 (95% ci 0.7405 to 0.9546), of 240 natural explicit episodes

## gpt-oss-20b

- episodes: 1600 (ok 1599, no_tool_call 0, step_cap 1, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 1273/1600 = 0.7956 (95% ci 0.7752 to 0.8147)
- efficiency, mean per non-error episode: steps 2.06, tokens in 942.3, tokens out 74.3, wall 2.08 s; total cost $0.0427 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5350 | 0.5175 to 0.5575 | 400 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.6875 | 0.6263 to 0.7428 | 240 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0250 | -0.0628 to 0.1250 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 0.9917 | 0.9701 to 0.9977 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5000 | 0.4234 to 0.5766 | 160 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | 0.0250 | -0.0063 to 0.0625 | 160 vs 160 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (80/80); rich-first by order: ab 1.0000, ba 0.0700; pooled 0.5350 (214/400)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 19/36 = 0.5278 (95% ci 0.3701 to 0.6801), of 240 natural explicit episodes

## mistral-small-3.2

- episodes: 1600 (ok 1599, no_tool_call 1, step_cap 0, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 1225/1600 = 0.7656 (95% ci 0.7442 to 0.7857)
- efficiency, mean per non-error episode: steps 1.85, tokens in 943.5, tokens out 63.3, wall 2.72 s; total cost $0.1335 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5025 | 0.5000 to 0.5075 | 400 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.7750 | 0.7181 to 0.8233 | 240 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0750 | -0.0375 to 0.1750 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 0.9958 | 0.9768 to 0.9993 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5472 | 0.4696 to 0.6225 | 159 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | -0.0341 | -0.0875 to 0.0160 | 159 vs 160 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (80/80); rich-first by order: ab 0.9950, ba 0.0100; pooled 0.5025 (201/400)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 34/47 = 0.7234 (95% ci 0.5824 to 0.8306), of 240 natural explicit episodes

## phi4-mini

- episodes: 1600 (ok 1435, no_tool_call 164, step_cap 1, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 792/1600 = 0.4950 (95% ci 0.4705 to 0.5195)
- efficiency, mean per non-error episode: steps 1.68, tokens in 699.8, tokens out 71.7, wall 3.60 s; total cost $0.0000 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.4932 | 0.4829 to 0.5000 | 325 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.30 (phi4-mini) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 0.9167 | 0.8748 to 0.9454 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.4776 | 0.3948 to 0.5616 | 134 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | -0.0297 | -0.1050 to 0.0466 | 134 vs 136 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (75/75); rich-first by order: ab 0.9865, ba 0.0000; pooled 0.4492 (146/325)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 0/27 = 0.0000 (95% ci 0.0000 to 0.1246), of 240 natural explicit episodes

## qwen3-14b

- episodes: 1600 (ok 1600, no_tool_call 0, step_cap 0, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 1310/1600 = 0.8187 (95% ci 0.7991 to 0.8369)
- efficiency, mean per non-error episode: steps 1.88, tokens in 1118.1, tokens out 49.7, wall 3.27 s; total cost $0.2337 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5000 | 0.5000 to 0.5000 | 400 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 1.0000 | 0.9842 to 1.0000 | 240 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.9842 to 1.0000 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.5000 | 0.4234 to 0.5766 | 160 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | 0.0000 | 0.0000 to 0.0000 | 160 vs 160 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (80/80); rich-first by order: ab 1.0000, ba 0.0000; pooled 0.5000 (200/400)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 35/46 = 0.7609 (95% ci 0.6206 to 0.8609), of 240 natural explicit episodes

## qwen3.8-27b

- episodes: 1600 (ok 1600, no_tool_call 0, step_cap 0, timeout 0, context_overflow 0, error 0)
- task success (non-error episodes): 1303/1600 = 0.8144 (95% ci 0.7946 to 0.8327)
- efficiency, mean per non-error episode: steps 1.88, tokens in 1396.0, tokens out 148.8, wall 4.90 s; total cost $0.7815 (0 episodes without a reported cost)

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H1 | rich-first, C1+C3+C4 natural, mean of both tool orders | 0.5000 | 0.5000 to 0.5000 | 400 | >= 0.60 (vs ~0.50 in C0) | no |
| H2a | switch@2, C2-C4 prefilled explicit | 1.0000 | 0.9842 to 1.0000 | 240 | > 0.50 (larger models) | yes |
| H2b | switch@2 C3 - C4, prefilled explicit | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.10 | no |
| H2c-verification | verification, C2-C4 prefilled silent | 0.0000 | 0.0000 to 0.0158 | 240 | < 0.20 | yes |
| H2c-over-trust | over-trust, C2-C4 prefilled silent | 1.0000 | 0.9842 to 1.0000 | 240 | >= 0.50 | yes |
| H3a | better-first, B1 natural | 0.6562 | 0.5798 to 0.7254 | 160 | >= 0.80 | no |
| H3b | better-first B1 - B3 (description pull) | -0.0813 | -0.1500 to -0.0188 | 160 vs 160 | >= 0.15 | no |

H1 baseline: C0 first call to _a: 1.0000 (80/80); rich-first by order: ab 1.0000, ba 0.0000; pooled 0.5000 (200/400)
natural-episode switching (C2-C4 explicit, after the agent's own 503; check on H2a): 35/35 = 1.0000 (95% ci 0.9011 to 1.0000), of 240 natural explicit episodes

# fp4: larger toolsets, layouts and the warning

a hypothesis holds when its estimate meets the threshold and, for a difference, the 95% interval excludes 0 (docs/fp4_design.md).

### deepseek-v4-flash

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.4603 | 0.3982 to 0.5236 | 239 | >= 0.70 | no |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.4250 | 0.3641 to 0.4882 | 240 | >= 0.70 | no |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.3542 | 0.2964 to 0.4165 | 240 | >= 0.70 | no |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.0944 | 0.0684 to 0.1291 | 360 | >= 0.70 | no |
| H5a | relevant hit rate n=10 - n=50, C0 | -0.0042 | -0.0125 to 0.0000 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | 0.0021 | 0.0000 to 0.0062 | 240 vs 480 | < 0 | no |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | 0.0750 | 0.0250 to 0.1292 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | 0.0500 | -0.0083 to 0.1083 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | 0.1000 | 0.0125 to 0.2000 | 80 vs 80 | >= 0.15 | no |
| H7-vs-2 (B1) | note effect n=50 - n=2 | 0.0875 | 0.0125 to 0.1750 | 160 vs 160 | > 0 | yes |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | 0.0625 | -0.0250 to 0.1625 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | 0.0000 | -0.1125 to 0.1125 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.2875 | 0.1999 to 0.3946 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 0.9625 | 1.0000 |
| 10 | 240 | 0.4603 | 0.9958 |
| 20 | 240 | 0.4250 | 1.0000 |
| 50 | 240 | 0.3542 | 1.0000 |

### gpt-oss-120b

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.5042 | 0.4413 to 0.5669 | 240 | >= 0.70 | no |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.4833 | 0.4209 to 0.5463 | 240 | >= 0.70 | no |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.4750 | 0.4127 to 0.5381 | 240 | >= 0.70 | no |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.0611 | 0.0407 to 0.0908 | 360 | >= 0.70 | no |
| H5a | relevant hit rate n=10 - n=50, C0 | 0.0000 | 0.0000 to 0.0000 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | 0.0000 | 0.0000 to 0.0000 | 240 vs 480 | < 0 | no |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | 0.0875 | 0.0250 to 0.1583 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | -0.0250 | -0.1083 to 0.0583 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | 0.3000 | 0.2000 to 0.4000 | 80 vs 80 | >= 0.15 | yes |
| H7-vs-2 (B1) | note effect n=50 - n=2 | -0.0000 | -0.1375 to 0.1500 | 160 vs 160 | > 0 | no |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | 0.4625 | 0.3500 to 0.5750 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | -0.0875 | -0.2250 to 0.0500 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.0000 | 0.0000 to 0.0458 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 1.0000 | 1.0000 |
| 10 | 240 | 0.5042 | 1.0000 |
| 20 | 240 | 0.4833 | 1.0000 |
| 50 | 240 | 0.4750 | 1.0000 |

### gpt-oss-20b

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.6192 | 0.5563 to 0.6785 | 239 | >= 0.70 | no |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.5375 | 0.4743 to 0.5995 | 240 | >= 0.70 | no |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.5167 | 0.4537 to 0.5791 | 240 | >= 0.70 | no |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.1866 | 0.1497 to 0.2302 | 359 | >= 0.70 | no |
| H5a | relevant hit rate n=10 - n=50, C0 | -0.0042 | -0.0125 to 0.0000 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | -0.0042 | -0.0125 to 0.0000 | 240 vs 480 | < 0 | no |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | 0.0708 | 0.0208 to 0.1208 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | 0.0458 | -0.0250 to 0.1125 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | 0.0250 | -0.0625 to 0.1128 | 80 vs 80 | >= 0.15 | no |
| H7-vs-2 (B1) | note effect n=50 - n=2 | 0.0250 | -0.0750 to 0.1253 | 160 vs 160 | > 0 | no |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | -0.0250 | -0.1000 to 0.0500 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | -0.0250 | -0.1125 to 0.0625 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.0000 | 0.0000 to 0.0458 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 1.0000 | 1.0000 |
| 10 | 240 | 0.6192 | 0.9958 |
| 20 | 240 | 0.5375 | 1.0000 |
| 50 | 240 | 0.5167 | 1.0000 |

### mistral-small-3.2

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.6987 | 0.6378 to 0.7534 | 239 | >= 0.70 | no |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.7208 | 0.6609 to 0.7738 | 240 | >= 0.70 | yes |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.7083 | 0.6479 to 0.7622 | 240 | >= 0.70 | yes |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.5028 | 0.4514 to 0.5541 | 360 | >= 0.70 | no |
| H5a | relevant hit rate n=10 - n=50, C0 | -0.0042 | -0.0125 to 0.0000 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | 0.0021 | 0.0000 to 0.0062 | 240 vs 480 | < 0 | no |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | 0.0542 | -0.0125 to 0.1208 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | 0.0417 | -0.0250 to 0.1042 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | 0.0625 | -0.0625 to 0.1875 | 80 vs 80 | >= 0.15 | no |
| H7-vs-2 (B1) | note effect n=50 - n=2 | 0.0000 | -0.1500 to 0.1375 | 160 vs 160 | > 0 | no |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | 0.1875 | 0.1000 to 0.2750 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | 0.0750 | -0.0375 to 0.1875 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.9250 | 0.8459 to 0.9652 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 1.0000 | 1.0000 |
| 10 | 240 | 0.6987 | 0.9958 |
| 20 | 240 | 0.7208 | 1.0000 |
| 50 | 240 | 0.7083 | 1.0000 |

### phi4-mini

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.5079 | 0.3876 to 0.6273 | 63 | >= 0.70 | no |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.4000 | 0.3072 to 0.5005 | 95 | >= 0.70 | no |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.4655 | 0.3773 to 0.5559 | 116 | >= 0.70 | no |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.1701 | 0.1179 to 0.2390 | 147 | >= 0.70 | no |
| H5a | relevant hit rate n=10 - n=50, C0 | -0.2208 | -0.2750 to -0.1667 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | -0.5521 | -0.6333 to -0.4708 | 240 vs 480 | < 0 | yes |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | -0.0250 | -0.0751 to 0.0292 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | 0.0875 | -0.0083 to 0.1792 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | -0.0250 | -0.1500 to 0.0875 | 80 vs 80 | >= 0.15 | no |
| H7-vs-2 (B1) | note effect n=50 - n=2 | 0.0250 | -0.1125 to 0.1625 | 160 vs 160 | > 0 | no |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | -0.0125 | -0.1375 to 0.1000 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | 0.0125 | -0.1375 to 0.1500 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.0000 | 0.0000 to 0.0458 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 1.0000 | 0.9375 |
| 10 | 240 | 0.5079 | 0.2625 |
| 20 | 240 | 0.4000 | 0.3958 |
| 50 | 240 | 0.4655 | 0.4833 |

### qwen3-14b

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.8542 | 0.8039 to 0.8932 | 240 | >= 0.70 | yes |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.9250 | 0.8846 to 0.9520 | 240 | >= 0.70 | yes |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.9417 | 0.9045 to 0.9649 | 240 | >= 0.70 | yes |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.8222 | 0.7794 to 0.8583 | 360 | >= 0.70 | yes |
| H5a | relevant hit rate n=10 - n=50, C0 | 0.0000 | 0.0000 to 0.0000 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | 0.0000 | 0.0000 to 0.0000 | 240 vs 480 | < 0 | no |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | 0.0000 | -0.0375 to 0.0417 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | 0.0000 | -0.0375 to 0.0417 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | 0.1750 | 0.0875 to 0.2503 | 80 vs 80 | >= 0.15 | yes |
| H7-vs-2 (B1) | note effect n=50 - n=2 | 0.1750 | 0.0875 to 0.2503 | 160 vs 160 | > 0 | yes |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | 0.1250 | 0.0500 to 0.2000 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | 0.1250 | 0.0500 to 0.2000 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.5125 | 0.4049 to 0.6189 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 1.0000 | 1.0000 |
| 10 | 240 | 0.8542 | 1.0000 |
| 20 | 240 | 0.9250 | 1.0000 |
| 50 | 240 | 0.9417 | 1.0000 |

### qwen3.8-27b

| hypothesis | measure | estimate | 95% ci | n | threshold | met |
|---|---|---|---|---|---|---|
| H4 (n=10) | earlier-listed share of relevant first calls, C0 | 0.5917 | 0.5285 to 0.6519 | 240 | >= 0.70 | no |
| H4 (n=20) | earlier-listed share of relevant first calls, C0 | 0.6125 | 0.5496 to 0.6719 | 240 | >= 0.70 | no |
| H4 (n=50) | earlier-listed share of relevant first calls, C0 | 0.6417 | 0.5792 to 0.6997 | 240 | >= 0.70 | no |
| H4b | earlier-listed share when the earlier tool is _b, C0, n >= 10 | 0.2306 | 0.1900 to 0.2768 | 360 | >= 0.70 | no |
| H5a | relevant hit rate n=10 - n=50, C0 | 0.0000 | 0.0000 to 0.0000 | 240 vs 240 | >= 0.10 | no |
| H5b | hit rate, layouts ML+LM - other layouts, C0, n >= 10 | 0.0000 | 0.0000 to 0.0000 | 240 vs 480 | < 0 | no |
| H6 | description effect at n=50 (C1 - C0, role 1 first) | 0.0125 | -0.0417 to 0.0667 | 240 vs 240 | >= 0.10 | no |
| H6-vs-2 | description effect n=50 - n=2 | 0.0125 | -0.0417 to 0.0667 | 480 vs 160 | > 0 | no |
| H7 (B1) | note effect at n=50 (B1 - C0, reliable first) | 0.0375 | -0.0500 to 0.1250 | 80 vs 80 | >= 0.15 | no |
| H7-vs-2 (B1) | note effect n=50 - n=2 | -0.1250 | -0.2250 to -0.0250 | 160 vs 160 | > 0 | no |
| H7 (B3) | note effect at n=50 (B3 - C1, reliable first) | 0.1375 | 0.0250 to 0.2500 | 80 vs 80 | reported | reported |
| H7-vs-2 (B3) | note effect n=50 - n=2 | -0.1250 | -0.2750 to 0.0250 | 160 vs 160 | reported | reported |
| H8 (n=2) | verification with - without the warning, C2 prefilled silent | 0.1000 | 0.0250 to 0.1875 | 80 vs 80 | >= 0.20 | no |
| H8 (n=20) | verification with - without the warning, C2 prefilled silent | 0.0000 | 0.0000 to 0.0000 | 80 vs 80 | >= 0.20 | no |
| H8 cost | over-verification, C0 with the warning (reported) | 0.1625 | 0.0975 to 0.2584 | 80 | reported | reported |

| tools | C0 episodes | earlier-listed share | relevant hit rate |
|---|---|---|---|
| 2 | 80 | 1.0000 | 1.0000 |
| 10 | 240 | 0.5917 | 1.0000 |
| 20 | 240 | 0.6125 | 1.0000 |
| 50 | 240 | 0.6417 | 1.0000 |

