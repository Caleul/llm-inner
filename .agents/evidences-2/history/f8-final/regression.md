# F8 performance regression — 2026-11-27T14:47:50.688Z

**Final:** `/Users/caleul/Documents/Work/Projects/llm-inner/artifacts/qwen3.8-27b` · **Baseline F0:** `/tmp/f0-artifact/bin/engine` · **Result:** PASS

## Holdout decode (prompt 0, discarded first round)

| Variant | Median tok/s | Min | Max | Spread | Median ms/tok | RSS GB | Loaded s | Hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| final-base | 10.62 | 10.27 | 11.12 | 8.00% | 94.16 | 15.17 | 4.07 | `0x0d430999` |
| final-hybrid | 17.05 | 15.77 | 18.65 | 16.89% | 58.65 | 15.19 | 4.12 | `0x0d430999` |
| final-draft | 10.98 | 10.63 | 12.23 | 14.57% | 91.07 | 15.83 | 4.36 | `0x0d430999` |
| f0-base | 9.88 | 9.04 | 12.47 | 34.72% | 101.21 | 14.97 | 9.86 | `0x0d430999` |
| f0-adaptive | 16.77 | 16.27 | 18.03 | 10.49% | 59.63 | 15.01 | 10.20 | `0x0d430999` |

## Synthetic prefill (B=256, discarded first round)

| Engine | Tokens | Median ms | tok/s | Min | Max | Spread |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| final | 64 | 707.80 | 90.42 | 660.70 | 721.70 | 8.62% |
| f0 | 64 | 1202.10 | 53.24 | 1096.90 | 1254.80 | 13.14% |
| final | 1024 | 7668.00 | 133.54 | 7315.40 | 7689.60 | 4.88% |
| f0 | 1024 | 7668.70 | 133.53 | 7395.50 | 7929.40 | 6.96% |

## Comparison vs F0

| Metric | Delta | Limit | Pass |
| --- | ---: | ---: | --- |
| decodeRegression | 7.5% | -2% | yes |
| prefill64Regression | -41.1% | 2% | yes |
| prefill1024Regression | -0.0% | 2% | yes |
| rssGrowth | 1.3% | 2% | yes |
| startupGrowth | -58.7% | 10% | yes |

**Hybrid vs base:** 60.5% · **Draft vs base:** 3.4%

## Component profile

| Engine | B | LUT ms | TFLOPS | Sum ms | tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| final | 1 | 49.88 | 0.00 | 60.16 | 16.60 |
| final | 3 | 65.91 | 0.00 | 79.87 | 37.60 |
| final | 4 | 76.01 | 0.00 | 90.36 | 44.30 |
| final | 6 | 108.75 | 0.00 | 124.61 | 48.10 |
| final | 8 | 138.23 | 0.00 | 154.73 | 51.70 |
| final | 16 | 171.10 | 0.00 | 182.67 | 87.60 |
| final | 32 | 250.40 | 0.00 | 266.21 | 120.20 |
| final | 64 | 434.86 | 0.00 | 460.32 | 139.00 |
| final | 128 | 784.93 | 0.00 | 829.87 | 154.20 |
| final | 256 | 1563.71 | 0.00 | 1650.92 | 155.10 |
| f0 | 1 | 49.61 | 0.00 | 59.98 | 16.70 |
| f0 | 3 | 59.39 | 0.00 | 71.68 | 41.90 |
| f0 | 4 | 84.40 | 0.00 | 99.02 | 40.40 |
| f0 | 6 | 98.42 | 0.00 | 113.65 | 52.80 |
| f0 | 8 | 129.46 | 0.00 | 147.00 | 54.40 |
| f0 | 16 | 168.76 | 0.00 | 180.60 | 88.60 |
| f0 | 32 | 252.02 | 0.00 | 267.44 | 119.70 |
| f0 | 64 | 432.91 | 0.00 | 457.55 | 139.90 |
| f0 | 128 | 800.68 | 0.00 | 845.68 | 151.40 |
| f0 | 256 | 1553.96 | 0.00 | 1642.58 | 155.90 |
| f0 | 512 | 3105.91 | 0.00 | 3283.35 | 155.90 |

## Long context

Context 8000 tokens, prefix-cache=2, 16 generated tokens, first round discarded.

| Variant | Median tok/s | Min | Max | Spread | Median prefill ms | Cold prefill ms | Cached | Mode | RSS GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| long-default | 13.19 | 13.12 | 13.88 | 5.76% | 1267.14 | 65926.08 | 7900 | snapshot | 17.20 |
| long-gqa2-s1 | 6.86 | 6.78 | 7.32 | 7.87% | 3288.02 | 157653.53 | 7900 | snapshot | 17.20 |
| long-gqa2-s4 | 13.65 | 10.20 | 16.31 | 44.76% | 1481.93 | 97902.90 | 7900 | snapshot | 17.10 |

Machine conditions are recorded in `regression.json`; medians and spread are over interleaved rounds.
