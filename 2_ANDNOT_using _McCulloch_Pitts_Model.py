# Generate ANDNOT function using McCulloch-Pitts neural net by a python program.
# Inputs
inputs = [(1,1), (1,0), (0,1), (0,0)]

# Weights and threshold
w1 = 1
w2 = -1
theta = 1

# Function
for x1, x2 in inputs:
    net = x1*w1 + x2*w2
    
    if net >= theta:
        output = 1
    else:
        output = 0
    
    print("Input:", x1, ",",  x2, "Output:", output)