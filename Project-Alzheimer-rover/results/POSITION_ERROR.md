# Position error against the rover's "around here" (SIMULATED)

125 item spots (25 on each of: coffee_table, dining_table, floor, kitchen_counter, sideboard), seed 0, rover starting at (3.2, 2.4).
**Pointed right** = the true item is within 1.0 m of where the rover stops and within 30 degrees of the way it faces. Simulated room and error; not a real-home measurement.

## All surfaces: pointed right / missed / refused

| error sigma | r = 0.15 m | r = 0.20 m | r = 0.30 m | r = 0.50 m |
|---|---|---|---|---|
| 0 cm | 99% / 0% / 1% | 99% / 0% / 1% | 99% / 0% / 1% | 98% / 0% / 2% |
| 3 cm | 99% / 0% / 1% | 99% / 0% / 1% | 99% / 0% / 1% | 98% / 0% / 2% |
| 5 cm | 99% / 0% / 1% | 99% / 0% / 1% | 99% / 0% / 1% | 98% / 0% / 2% |
| 10 cm | 92% / 6% / 2% | 92% / 6% / 2% | 93% / 4% / 3% | 97% / 0% / 3% |
| 20 cm | 69% / 29% / 2% | 69% / 29% / 2% | 72% / 26% / 2% | 80% / 17% / 3% |

## Pointed right, by surface, r = 0.20 m

| error sigma | coffee_table | dining_table | floor | kitchen_counter | sideboard |
|---|---|---|---|---|---|
| 0 cm | 96% | 100% | 100% | 100% | 100% |
| 3 cm | 96% | 100% | 100% | 100% | 100% |
| 5 cm | 96% | 100% | 100% | 100% | 100% |
| 10 cm | 92% | 96% | 88% | 88% | 96% |
| 20 cm | 80% | 64% | 44% | 80% | 76% |
