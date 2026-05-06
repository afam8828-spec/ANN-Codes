# Write a Python program to plot a few  activation functions that are being used in neural networks. 

import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-10, 10, 100)

# Sigmoid
y = 1 / (1 + np.exp(-x))
plt.plot(x, y)
plt.title("Sigmoid Function")
plt.show()

# Tanh
y = np.tanh(x)
plt.plot(x, y)
plt.title("Tanh Function")
plt.show()

# ReLU
y = np.maximum(0, x)
plt.plot(x, y)
plt.title("ReLU Function")
plt.show()

# Linear
y = x
plt.plot(x, y)
plt.title("Linear Function")
plt.show()









'''
import numpy as np
import matplotlib.pyplot as plt

# Create input values
x = np.linspace(-10, 10, 100)

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def linear(x):
    return x

# Plotting
plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.plot(x, sigmoid(x))
plt.title("Sigmoid")

plt.subplot(2, 2, 2)
plt.plot(x, tanh(x))
plt.title("Tanh")

plt.subplot(2, 2, 3)
plt.plot(x, relu(x))
plt.title("ReLU")

plt.subplot(2, 2, 4)
plt.plot(x, linear(x))
plt.title("Linear")

plt.tight_layout()
plt.show()
'''