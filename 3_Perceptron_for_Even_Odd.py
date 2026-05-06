# Write a Python Program using Perceptron Neural Network to recognize even and odd numbers. Given numbers are in ASCII from 0 to 9 
import numpy as np

# Training data (0–9 in binary)
X = [
    [0,0,0,0],  # 0
    [0,0,0,1],  # 1
    [0,0,1,0],  # 2
    [0,0,1,1],  # 3
    [0,1,0,0],  # 4
    [0,1,0,1],  # 5
    [0,1,1,0],  # 6
    [0,1,1,1],  # 7
    [1,0,0,0],  # 8
    [1,0,0,1]   # 9
]

# Even = 0, Odd = 1
Y = [0,1,0,1,0,1,0,1,0,1]

# Initialize weights
w = np.zeros(4)
b = 0
lr = 0.1

# Training
for epoch in range(10):
    for i in range(len(X)):
        x = np.array(X[i])
        target = Y[i]

        net = np.dot(w, x) + b

        if net >= 0:
            output = 1
        else:
            output = 0

        error = target - output

        w = w + lr * error * x
        b = b + lr * error

# Testing
for i in range(len(X)):
    x = np.array(X[i])
    net = np.dot(w, x) + b

    if net >= 0:
        output = 1
    else:
        output = 0

    print("Input:", X[i], "Output:", output)