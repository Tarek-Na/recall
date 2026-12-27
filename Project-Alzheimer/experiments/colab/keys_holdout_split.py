# Hold out a separate subset before this fit. Use no prior specialist weights.
held = []
fitting = []
counts = {True: 0, False: 0}
for row in sets[0]:
    positive = bool(row[2])
    counts[positive] += 1
    if (positive and counts[positive] % 4 == 0) or (not positive and counts[positive] % 2 == 0):
        held.append(row)
    else:
        fitting.append(row)
sets = [fitting, sets[1], held]
assert len({row[0] for group in sets for row in group}) == sum(map(len, sets))
print("Fit, calibration, holdout", list(map(len, sets)), flush=True)
