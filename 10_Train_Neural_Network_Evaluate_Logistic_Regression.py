# How to Train a Neural Network with TensorFlow/Pytorch and evaluation of logistic regression using tensorflow.
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Convert to binary (class 0 vs others for logistic regression)
y_binary = (y == 0).astype(int)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y_binary, test_size=0.2, random_state=42)

# Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train.reshape(-1,1), dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test.reshape(-1,1), dtype=torch.float32)

# ---------------- Logistic Regression ----------------
class LogisticModel(nn.Module):
    def __init__(self):
        super(LogisticModel, self).__init__()
        self.linear = nn.Linear(4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.linear(x))

log_model = LogisticModel()
criterion = nn.BCELoss()
optimizer = optim.SGD(log_model.parameters(), lr=0.1)

# Train Logistic Regression
for epoch in range(1000):
    outputs = log_model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Evaluate Logistic Regression
with torch.no_grad():
    preds = (log_model(X_test) > 0.5).float()
    acc = (preds.eq(y_test).sum().item()) / y_test.size(0)
    print("Logistic Regression Accuracy:", acc)


# ---------------- Neural Network ----------------
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(4, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x

nn_model = SimpleNN()
optimizer = optim.Adam(nn_model.parameters(), lr=0.01)

# Train Neural Network
for epoch in range(1000):
    outputs = nn_model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# Evaluate Neural Network
with torch.no_grad():
    preds = (nn_model(X_test) > 0.5).float()
    acc = (preds.eq(y_test).sum().item()) / y_test.size(0)
    print("Neural Network Accuracy:", acc)