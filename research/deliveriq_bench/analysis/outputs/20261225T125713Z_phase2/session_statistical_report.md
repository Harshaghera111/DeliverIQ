# Independent Multi-Session Statistical Analysis (20261225T125713Z_phase2)

- **Independent Sessions:** 5
- **Session-Cluster Bootstrap:** 2000 replicates (95% percentile CI, `seed=42`)

## 1. Session Inventory

| Session ID | Run ID | Data Seed | Order Seed | Warmup | Repeats |
|---|---|---:|---:|---:|---:|
| `session_01` | `20261225T125713Z_phase2_session_01_seed42` | 42 | 542 | 5 | 100 |
| `session_02` | `20261225T125713Z_phase2_session_02_seed1042` | 1042 | 1542 | 5 | 100 |
| `session_03` | `20261225T125713Z_phase2_session_03_seed2042` | 2042 | 2542 | 5 | 100 |
| `session_04` | `20261225T125713Z_phase2_session_04_seed3042` | 3042 | 3542 | 5 | 100 |
| `session_05` | `20261225T125713Z_phase2_session_05_seed4042` | 4042 | 4542 | 5 | 100 |

## 2. Pooled Estimates & 95% Session-Cluster Bootstrap CIs

| Mode | Batch Size | Sessions | Total Iters | Pooled Median (ms) | 95% CI (ms) | Pooled P95 (ms) | Pooled Std (ms) |
|---|---:|---:|---:|---:|---|---:|---:|
| `cpu_n1` | 1 | 5 | 500 | 5.9690 | [5.3752, 6.4623] | 9.3590 | 1.5193 |
| `cpu_n1` | 2 | 5 | 500 | 5.7692 | [5.2112, 6.4243] | 9.2232 | 2.2875 |
| `cpu_n1` | 4 | 5 | 500 | 6.7077 | [5.6615, 8.9895] | 12.0746 | 2.4773 |
| `cpu_n1` | 8 | 5 | 500 | 6.5263 | [5.8199, 7.5097] | 11.8935 | 2.6372 |
| `cpu_n1` | 16 | 5 | 500 | 7.8508 | [6.4357, 8.8284] | 13.0230 | 2.4596 |
| `cpu_n1` | 32 | 5 | 500 | 9.0830 | [8.0500, 10.1193] | 14.7750 | 2.7543 |
| `cpu_n1` | 128 | 5 | 500 | 13.3826 | [12.9430, 13.7587] | 22.0423 | 3.3034 |
| `cpu_n1` | 512 | 5 | 500 | 26.5494 | [25.4737, 31.8249] | 42.0080 | 6.0703 |
| `cpu_n1` | 1024 | 5 | 500 | 39.2167 | [37.9271, 43.0096] | 57.2319 | 6.9673 |
| `cpu_n1` | 4096 | 5 | 500 | 101.6538 | [97.4331, 110.2297] | 131.4153 | 12.8575 |
| `cpu_n1` | 8192 | 5 | 500 | 169.2376 | [164.9607, 173.0123] | 198.5384 | 13.0279 |
| `cpu_nall` | 1 | 5 | 500 | 52.1630 | [46.8910, 55.3859] | 61.9789 | 9.0174 |
| `cpu_nall` | 2 | 5 | 500 | 47.5379 | [45.6407, 49.9965] | 58.6073 | 9.0686 |
| `cpu_nall` | 4 | 5 | 500 | 47.5595 | [45.6249, 52.9867] | 60.9193 | 9.6138 |
| `cpu_nall` | 8 | 5 | 500 | 46.7476 | [45.3747, 49.5050] | 58.4007 | 9.4611 |
| `cpu_nall` | 16 | 5 | 500 | 46.3903 | [45.2445, 47.9160] | 57.3093 | 8.0644 |
| `cpu_nall` | 32 | 5 | 500 | 45.4739 | [44.2885, 47.0505] | 57.6111 | 7.8612 |
| `cpu_nall` | 128 | 5 | 500 | 55.1623 | [52.8135, 56.8709] | 62.0525 | 11.2614 |
| `cpu_nall` | 512 | 5 | 500 | 73.8440 | [73.1357, 74.9691] | 87.2681 | 10.4659 |
| `cpu_nall` | 1024 | 5 | 500 | 74.4907 | [73.4222, 75.4252] | 85.3829 | 10.8329 |
| `cpu_nall` | 4096 | 5 | 500 | 75.3480 | [74.3754, 78.2219] | 91.1116 | 9.9197 |
| `cpu_nall` | 8192 | 5 | 500 | 75.3993 | [74.4966, 84.2455] | 88.8961 | 9.8684 |
| `gpu_compute` | 1 | 5 | 500 | 0.1733 | [0.1602, 0.2243] | 0.4285 | 0.1283 |
| `gpu_compute` | 2 | 5 | 500 | 0.2115 | [0.1810, 0.2791] | 0.5018 | 0.3480 |
| `gpu_compute` | 4 | 5 | 500 | 0.2032 | [0.1903, 0.2418] | 0.3637 | 0.0840 |
| `gpu_compute` | 8 | 5 | 500 | 0.2164 | [0.1971, 0.2751] | 0.4893 | 0.1097 |
| `gpu_compute` | 16 | 5 | 500 | 0.2161 | [0.1957, 0.2520] | 0.4526 | 0.1097 |
| `gpu_compute` | 32 | 5 | 500 | 0.2904 | [0.2330, 0.4265] | 0.8935 | 0.5527 |
| `gpu_compute` | 128 | 5 | 500 | 0.2270 | [0.2062, 0.2741] | 0.5697 | 0.1544 |
| `gpu_compute` | 512 | 5 | 500 | 0.2329 | [0.2142, 0.4495] | 0.5665 | 0.1427 |
| `gpu_compute` | 1024 | 5 | 500 | 0.2331 | [0.2254, 0.2416] | 0.4550 | 0.1097 |
| `gpu_compute` | 4096 | 5 | 500 | 0.4775 | [0.4605, 0.4870] | 0.6429 | 0.0829 |
| `gpu_compute` | 8192 | 5 | 500 | 0.7096 | [0.6920, 0.7554] | 0.9553 | 0.1288 |
| `gpu_transfer_predict` | 1 | 5 | 500 | 0.4182 | [0.3945, 0.4463] | 0.8399 | 0.1770 |
| `gpu_transfer_predict` | 2 | 5 | 500 | 0.5109 | [0.4528, 0.6871] | 1.0915 | 0.2742 |
| `gpu_transfer_predict` | 4 | 5 | 500 | 0.3778 | [0.3594, 0.3880] | 0.7519 | 0.1543 |
| `gpu_transfer_predict` | 8 | 5 | 500 | 0.4383 | [0.3998, 0.5900] | 1.0091 | 0.2465 |
| `gpu_transfer_predict` | 16 | 5 | 500 | 0.4390 | [0.4100, 0.5389] | 0.8330 | 0.1970 |
| `gpu_transfer_predict` | 32 | 5 | 500 | 0.4125 | [0.3732, 0.4522] | 0.8373 | 0.2036 |
| `gpu_transfer_predict` | 128 | 5 | 500 | 0.4603 | [0.4420, 0.4838] | 0.9320 | 0.2039 |
| `gpu_transfer_predict` | 512 | 5 | 500 | 0.4484 | [0.3732, 0.5101] | 0.8151 | 0.1913 |
| `gpu_transfer_predict` | 1024 | 5 | 500 | 0.4734 | [0.4481, 0.5497] | 1.0808 | 0.2415 |
| `gpu_transfer_predict` | 4096 | 5 | 500 | 0.7176 | [0.6725, 0.8858] | 1.5196 | 0.3119 |
| `gpu_transfer_predict` | 8192 | 5 | 500 | 1.0514 | [1.0149, 1.1367] | 1.7138 | 0.3981 |
| `gpu_full_e2e` | 1 | 5 | 500 | 6.0541 | [5.3758, 7.0844] | 10.1354 | 2.5183 |
| `gpu_full_e2e` | 2 | 5 | 500 | 6.0373 | [5.6042, 7.2158] | 9.4281 | 1.5735 |
| `gpu_full_e2e` | 4 | 5 | 500 | 6.1969 | [5.6873, 7.2810] | 10.2938 | 2.2832 |
| `gpu_full_e2e` | 8 | 5 | 500 | 5.8538 | [5.4580, 8.3160] | 10.2189 | 2.2942 |
| `gpu_full_e2e` | 16 | 5 | 500 | 6.1303 | [5.6024, 7.2578] | 9.2382 | 1.5556 |
| `gpu_full_e2e` | 32 | 5 | 500 | 5.8164 | [5.5050, 6.0963] | 8.6550 | 1.3436 |
| `gpu_full_e2e` | 128 | 5 | 500 | 6.7901 | [6.0364, 8.4931] | 10.7595 | 1.8500 |
| `gpu_full_e2e` | 512 | 5 | 500 | 6.6627 | [6.4198, 7.1482] | 10.6631 | 1.7278 |
| `gpu_full_e2e` | 1024 | 5 | 500 | 7.4193 | [6.9431, 9.1510] | 13.3621 | 2.6583 |
| `gpu_full_e2e` | 4096 | 5 | 500 | 12.3788 | [11.4763, 13.4291] | 16.8881 | 2.3518 |
| `gpu_full_e2e` | 8192 | 5 | 500 | 17.6013 | [17.1372, 19.2081] | 25.0528 | 4.6650 |

## 3. Session-Paired Speedup Comparisons (Identical `input_hash` per Session)

| Comparison | Batch Size | Paired Sessions | Speedup (x) | 95% CI (x) | Session Min–Max (x) | Paired Wilcoxon $p$ |
|---|---:|---:|---:|---|---|---:|
| E2E: cpu_n1 vs gpu_full_e2e | 1 | 5 | 1.80x | [1.49x, 2.47x] | 1.42x–2.95x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 2 | 5 | 1.97x | [1.71x, 2.48x] | 1.64x–2.78x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 4 | 5 | 1.90x | [1.76x, 2.05x] | 1.69x–2.14x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 8 | 5 | 2.04x | [1.68x, 2.24x] | 1.72x–2.32x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 16 | 5 | 2.28x | [1.97x, 2.51x] | 1.95x–2.72x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 32 | 5 | 2.63x | [2.41x, 3.01x] | 2.31x–3.18x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 128 | 5 | 2.84x | [2.64x, 3.11x] | 2.74x–3.27x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 512 | 5 | 5.08x | [4.58x, 5.66x] | 4.08x–6.37x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 1024 | 5 | 6.23x | [4.98x, 7.29x] | 4.31x–7.84x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 4096 | 5 | 8.80x | [8.19x, 10.21x] | 8.03x–11.52x | 0.0625 |
| E2E: cpu_n1 vs gpu_full_e2e | 8192 | 5 | 10.42x | [9.56x, 10.82x] | 9.12x–11.06x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 1 | 5 | 9.58x | [8.31x, 10.71x] | 7.52x–11.03x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 2 | 5 | 9.08x | [7.96x, 9.67x] | 7.94x–10.06x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 4 | 5 | 8.61x | [7.40x, 9.47x] | 6.37x–9.85x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 8 | 5 | 9.12x | [6.48x, 10.27x] | 5.98x–11.43x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 16 | 5 | 8.64x | [7.74x, 9.32x] | 7.72x–9.38x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 32 | 5 | 9.21x | [8.73x, 9.60x] | 8.41x–9.79x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 128 | 5 | 9.29x | [7.86x, 10.26x] | 7.33x–10.54x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 512 | 5 | 12.39x | [11.46x, 13.04x] | 10.46x–13.49x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 1024 | 5 | 11.31x | [9.41x, 11.99x] | 8.38x–12.28x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 4096 | 5 | 7.22x | [7.02x, 7.61x] | 7.12x–7.75x | 0.0625 |
| E2E: cpu_nall vs gpu_full_e2e | 8192 | 5 | 5.25x | [4.80x, 5.63x] | 4.57x–5.80x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 1 | 5 | 34.44x | [24.74x, 39.26x] | 13.96x–40.28x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 2 | 5 | 27.27x | [18.97x, 34.60x] | 16.49x–44.33x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 4 | 5 | 33.02x | [28.81x, 37.75x] | 26.60x–37.15x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 8 | 5 | 30.15x | [21.37x, 37.12x] | 15.39x–42.21x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 16 | 5 | 36.33x | [28.82x, 42.77x] | 26.09x–49.07x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 32 | 5 | 31.28x | [22.54x, 39.11x] | 19.92x–39.73x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 128 | 5 | 58.95x | [50.07x, 65.04x] | 43.51x–76.77x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 512 | 5 | 113.99x | [57.01x, 143.58x] | 51.94x–162.85x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 1024 | 5 | 168.25x | [160.35x, 181.85x] | 156.73x–186.87x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 4096 | 5 | 212.89x | [200.07x, 238.33x] | 196.22x–251.28x | 0.0625 |
| Predict-Only: cpu_n1 vs gpu_compute | 8192 | 5 | 238.50x | [227.10x, 246.24x] | 210.07x–250.19x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 1 | 5 | 300.96x | [241.71x, 327.57x] | 156.54x–343.95x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 2 | 5 | 224.74x | [170.11x, 262.21x] | 146.35x–297.78x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 4 | 5 | 234.11x | [203.62x, 264.49x] | 179.28x–279.85x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 8 | 5 | 215.99x | [166.88x, 242.51x] | 118.82x–243.96x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 16 | 5 | 214.65x | [183.57x, 242.41x] | 181.88x–276.09x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 32 | 5 | 156.60x | [109.99x, 194.33x] | 94.90x–210.10x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 128 | 5 | 243.00x | [207.52x, 265.11x] | 177.23x–314.17x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 512 | 5 | 317.06x | [163.97x, 341.62x] | 150.49x–346.53x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 1024 | 5 | 319.58x | [308.67x, 327.08x] | 292.60x–328.87x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 4096 | 5 | 157.80x | [153.10x, 169.84x] | 150.65x–188.25x | 0.0625 |
| Predict-Only: cpu_nall vs gpu_compute | 8192 | 5 | 106.26x | [101.66x, 115.58x] | 101.60x–119.05x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 1 | 5 | 14.27x | [13.30x, 15.47x] | 13.04x–17.21x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 2 | 5 | 11.29x | [9.11x, 12.24x] | 9.42x–12.14x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 4 | 5 | 17.75x | [15.02x, 23.31x] | 14.37x–26.62x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 8 | 5 | 14.89x | [11.97x, 15.89x] | 8.92x–17.25x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 16 | 5 | 17.88x | [15.30x, 19.29x] | 14.22x–19.32x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 32 | 5 | 22.02x | [18.68x, 25.69x] | 17.32x–30.07x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 128 | 5 | 29.07x | [27.28x, 30.60x] | 26.62x–31.41x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 512 | 5 | 59.21x | [52.87x, 71.45x] | 49.64x–76.60x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 1024 | 5 | 82.84x | [70.66x, 94.84x] | 44.21x–102.69x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 4096 | 5 | 141.66x | [122.49x, 154.97x] | 109.05x–158.91x | 0.0625 |
| Host->Host: cpu_n1 vs gpu_transfer_predict | 8192 | 5 | 160.96x | [152.80x, 165.70x] | 137.88x–169.52x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 1 | 5 | 124.73x | [105.15x, 139.72x] | 100.10x–151.00x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 2 | 5 | 93.05x | [68.71x, 106.11x] | 63.25x–110.65x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 4 | 5 | 125.87x | [118.68x, 147.67x] | 116.78x–161.97x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 8 | 5 | 106.65x | [80.88x, 115.61x] | 60.75x–120.72x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 16 | 5 | 105.66x | [89.51x, 110.69x] | 85.23x–118.50x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 32 | 5 | 110.23x | [103.23x, 119.45x] | 99.36x–122.98x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 128 | 5 | 119.84x | [111.40x, 125.27x] | 104.37x–128.52x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 512 | 5 | 164.69x | [145.26x, 198.33x] | 140.20x–219.90x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 1024 | 5 | 157.35x | [136.54x, 165.67x] | 85.52x–170.88x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 4096 | 5 | 105.00x | [88.98x, 111.61x] | 81.69x–114.96x | 0.0625 |
| Host->Host: cpu_nall vs gpu_transfer_predict | 8192 | 5 | 71.71x | [66.94x, 80.45x] | 58.24x–83.08x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 1 | 5 | 0.11x | [0.10x, 0.13x] | 0.09x–0.14x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 2 | 5 | 0.12x | [0.11x, 0.14x] | 0.11x–0.15x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 4 | 5 | 0.14x | [0.12x, 0.19x] | 0.12x–0.21x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 8 | 5 | 0.14x | [0.13x, 0.15x] | 0.12x–0.17x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 16 | 5 | 0.17x | [0.14x, 0.19x] | 0.13x–0.20x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 32 | 5 | 0.20x | [0.18x, 0.22x] | 0.17x–0.24x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 128 | 5 | 0.24x | [0.24x, 0.25x] | 0.24x–0.26x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 512 | 5 | 0.36x | [0.35x, 0.43x] | 0.35x–0.48x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 1024 | 5 | 0.53x | [0.51x, 0.58x] | 0.50x–0.62x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 4096 | 5 | 1.35x | [1.29x, 1.43x] | 1.26x–1.39x | 0.0625 |
| CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall | 8192 | 5 | 2.24x | [2.03x, 2.30x] | 1.98x–2.37x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 1 | 5 | 0.19x | [0.17x, 0.24x] | 0.16x–0.27x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 2 | 5 | 0.22x | [0.19x, 0.27x] | 0.18x–0.30x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 4 | 5 | 0.22x | [0.20x, 0.26x] | 0.19x–0.28x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 8 | 5 | 0.22x | [0.21x, 0.26x] | 0.20x–0.29x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 16 | 5 | 0.26x | [0.22x, 0.31x] | 0.22x–0.34x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 32 | 5 | 0.29x | [0.26x, 0.33x] | 0.25x–0.34x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 128 | 5 | 0.31x | [0.29x, 0.36x] | 0.30x–0.40x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 512 | 5 | 0.41x | [0.38x, 0.46x] | 0.38x–0.50x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 1024 | 5 | 0.55x | [0.51x, 0.63x] | 0.51x–0.66x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 4096 | 5 | 1.22x | [1.15x, 1.38x] | 1.12x–1.49x | 0.0625 |
| CPU Scaling (E2E): cpu_n1 vs cpu_nall | 8192 | 5 | 1.98x | [1.90x, 2.02x] | 1.86x–2.03x | 0.0625 |

## 4. Assumptions and Limitations

1. **Session-Cluster Resampling:** Bootstrap 95% CIs resample whole independent sessions with replacement, preserving within-session serial correlation and per-session `input_hash` pairing across modes. Correlated within-session iterations are never treated as independent sessions.
2. **Small Session Count ($S=5$):** With $S=5$ independent sessions, a two-sided Wilcoxon signed-rank test on paired session medians has a theoretical minimum achievable $p$-value of $2 / 2^{5} = 0.0625$. Non-significance at $\alpha=0.05$ under $S=5$ reflects sample-size resolution rather than absence of effect; always inspect the 95% bootstrap CIs and per-session consistency.
3. **Per-Session vs. Pooled Spread:** `per_session_summary.csv` reports within-session medians, P95, and standard deviations alongside `pooled_summary.csv` (`session_median_mean_ms` and `session_median_std_ms`) to separate within-session noise from between-session variance.
