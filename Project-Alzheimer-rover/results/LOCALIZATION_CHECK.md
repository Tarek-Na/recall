# Lidar agreement at the estimated pose

These scans are synthetic. Each seed used 1000 random free-floor poses with 360 beams, 0.01 m Gaussian range noise and a 12 m maximum range. Translations had random directions. Every estimate included Gaussian heading noise with a 2° standard deviation. The rotation case also turned the pose and heading 180° about the room centre.

Seed A (101) selected the highest observed cutoff with at most 1% false-lost across the pooled 0–0.10 m cases. The cutoff was **0.6027777777777777** with 0.93% false-lost. Acceptance also requires at least 90 valid beams. A match is within 0.10 m of an occupied cell.

## Held-out seed B (202)

Pooled false-lost was 1.13%. False-lost counts rejected estimates up to 0.10 m. Missed-lost counts accepted estimates above 0.10 m or in the rotation case. Percentiles describe the fraction of valid beams that matched.

| Error | P01 | P05 | Median | P95 | P99 | False-lost | Missed-lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.00 m | 0.719 | 0.819 | 1.000 | 1.000 | 1.000 | 0.0% | — |
| 0.05 m | 0.678 | 0.769 | 0.992 | 1.000 | 1.000 | 0.1% | — |
| 0.10 m | 0.572 | 0.625 | 0.825 | 0.989 | 0.994 | 3.3% | — |
| 0.15 m | 0.278 | 0.339 | 0.537 | 0.756 | 0.856 | — | 34.2% |
| 0.20 m | 0.058 | 0.119 | 0.410 | 0.689 | 0.747 | — | 16.4% |
| 0.30 m | 0.042 | 0.058 | 0.260 | 0.639 | 0.708 | — | 8.3% |
| 0.50 m | 0.042 | 0.053 | 0.161 | 0.570 | 0.664 | — | 3.8% |
| 1.00 m | 0.017 | 0.031 | 0.094 | 0.431 | 0.575 | — | 0.9% |
| 2.00 m | 0.006 | 0.017 | 0.053 | 0.231 | 0.358 | — | 0.0% |
| 180° rotation | 0.500 | 0.583 | 0.764 | 0.847 | 0.869 | — | 93.4% |

**93.4% of rotated estimates passed.** The opposite walls line up after a half-turn, so many beams still match. The check can also miss shifts along a wall and small heading errors. Two poses with identical visible geometry produce indistinguishable scans. Agreement alone cannot establish a unique pose.
