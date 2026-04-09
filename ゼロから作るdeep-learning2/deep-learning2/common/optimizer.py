
import numpy as np

'''
重みの更新=最適化(Optimaize)
 - SGD
 - Adam => ゼロから作るdeepLearning1にて詳細
 - Momentum => ゼロから作るdeepLearning1にて詳細
 - AdaGrad => ゼロから作るdeepLearning1にて詳細
'''

# --------------------------------------
# SGD(確率的勾配降下法) W = W - n*dL/dW ※nは学習率
# --------------------------------------
# paramsは重みのリスト、gradsには勾配のリストが同じインデックスで対応する形で格納されている
class SGD:
    def __init__(self, lr=0.01):
        self.lr = lr # 学習率
    
    def update(self, params, grads):
        for i in range(len(params)):
            params[i] -= self.lr * grads[i]


# 3.4.1 Implement training code
class Adam:
    """
    Adam (http://arxiv.org/abs/1412.6980v8)
    """
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.iter = 0
        self.m = None
        self.v = None

    def update(self, params, grads):
        if self.m is None:
            self.m, self.v = [], []

            for param in params:
                self.m.append(np.zeros_like(param))
                self.v.append(np.zeros_like(param))

        self.iter += 1
        lr_t = self.lr * np.sqrt(1.0 - self.beta2 ** self.iter) / (1.0 - self.beta1 ** self.iter)

        for i in range(len(params)):
            self.m[i] += (1 - self.beta1) * (grads[i] - self.m[i])
            self.v[i] += (1 - self.beta2) * (grads[i] ** 2 - self.v[i])

            params[i] -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + 1e-7)
