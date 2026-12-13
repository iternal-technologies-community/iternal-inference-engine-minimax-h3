| Bridge | Loss Mode | Params | L50 Ctr Cos | Reader Cos | Block0 Frob | EffRank |
|---|---|---:|---:|---:|---:|---:|
| `procrustes` | `full_hero` | 5,120 | 0.6068 | 0.6392 | 0.1555 | 1346.31 |
| `ridge_spread` | `full_hero` | 5,120 | 0.7316 | 0.7543 | 0.0922 | 1126.55 |
| `hyperstream_journey` | `full_hero` | 186,840,332 | 0.7960 | 0.8476 | 0.0515 | 1032.96 |
| `hyperstream_multidepth` | `full_hero` | 238,230,796 | 0.8074 | 0.8540 | 0.0498 | 982.96 |
| `collapsed_mlp` | `full_hero` | 209,814,528 | 0.8174 | 0.8515 | 0.0511 | 721.51 |
| `qformer_neg` | `full_hero` | 43,075,584 | 0.7052 | 0.6995 | 0.2479 | 53.48 |
| `hyperstream_journey` | `raw_mse_only` | 186,840,332 | 0.8340 | 0.8397 | 0.0625 | 915.78 |
| `hyperstream_journey` | `mean_centered_only` | 186,840,332 | 0.8313 | 0.8412 | 0.0595 | 865.71 |
| `hyperstream_journey` | `plus_frozen_reader` | 186,840,332 | 0.8002 | 0.8495 | 0.0540 | 1012.05 |
| `hyperstream_journey` | `no_token0_sink` | 186,840,332 | 0.7948 | 0.8474 | 0.0512 | 1040.67 |
| `hyperstream_journey` | `no_special_upweight` | 186,840,332 | 0.7987 | 0.8497 | 0.0506 | 1028.79 |
