import numpy as np


class LinearRegression:

    def __init__(self, lr = 0.001, n_iters=1000):
        #learning rate
        self.lr = lr
        self.n_iters = n_iters

        # Start gradient decent with zero weights 
        self.weights = None
        self.bias = None

# Training model 
    def fit(self, X, y):
        n_samples, n_features = X.shape 
        self.weights = np.zeros(n_features)
        self.bias = 0

# Gradient decent loop 

        for _ in range(self.n_iters):
            y_pred = np.dot(X, self.weights) + self.bias

            dw = (1/n_samples) * np.dot(X.T, (y_pred-y)) #weights
            db = (1/n_samples) * np.sum(y_pred-y) #bias
            
            #Update weights
            self.weights = self.weights - self.lr * dw
            self.bias = self.bias - self.lr * db 

    # Prediction
    def predict(self, X):
        y_pred = np.dot(X, self.weights) + self.bias
        return y_pred 