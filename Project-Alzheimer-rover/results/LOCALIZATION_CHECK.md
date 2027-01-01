# Lidar agreement and alternative poses

Each case used 200 simulated free-floor poses in the example room. The same 360-beam scans were reused across cases within each seed. Range noise had a 0.01 m standard deviation and the maximum range was 12 m. Every estimate included Gaussian heading noise with a 2° standard deviation. Translations used random directions. Wall shifts ran parallel to the closest wall toward the longer stretch of room. The rotation turned the position and heading 180° about the room centre.

The absolute check requires 90 valid beams and a match fraction of at least 0.6027777777777777 within 0.10 m of occupied cells. The combined check also rejects a pose if another free pose at least 0.30 m away or 20° apart fits better by more than **21.11%** of valid beams.

Seed A (101) selected the smallest margin with at most 1% false-lost across 600 estimates with errors up to 0.10 m. The combined check rejected 1.00%, including 0.50% rejected by the absolute check.

## Held-out seed B (202)

False-lost through 0.10 m was 1.17% with the absolute check and 1.50% with the combined check. Passes above 0.10 m and for half-turns are missed losses.

| Error | Absolute passes / 200 | Combined passes / 200 |
|---|---:|---:|
| 0.00 m | 200 (100.0%) | 200 (100.0%) |
| 0.05 m | 200 (100.0%) | 200 (100.0%) |
| 0.10 m | 193 (96.5%) | 191 (95.5%) |
| 0.15 m | 56 (28.0%) | 49 (24.5%) |
| 0.20 m | 33 (16.5%) | 14 (7.0%) |
| 0.30 m | 16 (8.0%) | 0 (0.0%) |
| 0.50 m | 9 (4.5%) | 0 (0.0%) |
| 1.00 m | 1 (0.5%) | 0 (0.0%) |
| 2.00 m | 0 (0.0%) | 0 (0.0%) |
| 180° rotation | 184 (92.0%) | 77 (38.5%) |
| 0.5 m parallel to wall | 78 (39.0%) | 0 (0.0%) |
| 1.0 m parallel to wall | 33 (16.5%) | 2 (1.0%) |
| 1.5 m parallel to wall | 30 (15.0%) | 0 (0.0%) |

A half-turn can align opposite walls and a parallel shift can preserve many wall returns. These errors can still pass when the improvement stays within the margin. Identical views tie. The coarse search can also miss a better match between sampled poses.

On Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, the search took 36.2 ms per scan on average (p95 53.6 ms) on seed B. The full experiment took 33.0 s with four processes.
