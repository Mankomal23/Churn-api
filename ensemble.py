import numpy as np

class EnsembleModel:
    def __init__(self, m1, m2, w1=0.55, w2=0.45):
        self.m1, self.m2, self.w1, self.w2 = m1, m2, w1, w2

    def predict_proba(self, X):
        p1 = self.m1.predict_proba(X)[:, 1]
        p2 = self.m2.predict_proba(X)[:, 1]
        blended = self.w1 * p1 + self.w2 * p2
        return np.column_stack([1 - blended, blended])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)