import numpy as np

# Step 1: Define 4 patterns (bipolar form: -1, 1)
patterns = np.array([
    [1, -1, 1, -1],
    [1, 1, -1, -1],
    [-1, -1, 1, 1],
    [-1, 1, -1, 1]
])

# Step 2: Initialize weight matrix
n = patterns.shape[1]
W = np.zeros((n, n))

# Step 3: Train network (Hebbian learning)
for p in patterns:
    W += np.outer(p, p)

# Remove self-connections
np.fill_diagonal(W, 0)

print("Weight Matrix:\n", W)

# Step 4: Test with noisy input
test = np.array([1, -1, 1, 1])  # slightly changed pattern

print("\nInitial Input:", test)

# Step 5: Update rule (one iteration)
for i in range(n):
    net = np.dot(W[i], test)
    if net >= 0:
        test[i] = 1
    else:
        test[i] = -1

print("Recovered Pattern:", test)