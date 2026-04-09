
import numpy as np
from common.functions import softmax, cross_entropy_error

# --------------------------------------
# 行列の積
# --------------------------------------
class Matmul:
    def __init__(self, W):
        self.params = [W] # 重み層
        self.grads = [np.zeros_like(W)] # 勾配(偏微分)初期値 ※Wの形状を引き継いで0値の配列生成
        self.x = None

    def forward(self, x):
        W, = self.params
        out = np.dot(x, W) # 入力と重みの行列積
        self.x = x # 入力値の更新
        return out

    def backward(self, dout):
        W, = self.params
        dx = np.dot(dout, W.T) # 出力値の勾配(偏微分)の逆伝播 dyi/dxi = Wij を利用。詳しくは => https://www.youtube.com/watch?v=X8hK4ovQoLg
        dW = np.dot(self.x.T, dout) # 重みの勾配(偏微分)の逆伝播
        self.grads[0][...] = dW # 重み勾配の更新 ※self.grads[0] = dW も同じだが[...]だと深いコピーになる
        return dx

# --------------------------------------
# シグモイド関数
# --------------------------------------
class Sigmoid:
    def __init__(self):
        self.params = []
        self.grads = []
        self.out = None

    def forward(self, x):
        out =  1 / (1 + np.exp(-x))
        self.out = out
        return out

    def backward(self, dout):
        dx = dout * (1.0 - self.out) * self.out # dL/dy*y(1-y) ※ y(1-y)はシグモイド関数の微分 詳細は覚えなくていいので数式だけ覚える。 dL/dyと掛け算しているのは微分の連鎖律を適用
        return dx

# --------------------------------------
# アフィン(全結合)関数
# --------------------------------------
class Affine:
    def __init__(self, W, b):
        self.params = [W, b]
        self.grads = [np.zeros_like(W), np.zeros_like(b)] # 勾配(偏微分)初期値
        self.x = None

    def forward(self, x):
        W, b = self.params
        out = np.dot(x, W) + b# 入力と重みの行列積 + バイアス
        self.x = x # 入力値の更新
        return out

    def backward(self, dout):
        W, b = self.params
        dx = np.dot(dout, W.T) # 行列積(乗算)ノードの逆伝播 = 出力値の勾配(偏微分)の逆伝播 dyi/dxi = Wij を利用。詳しくは => https://www.youtube.com/watch?v=X8hK4ovQoLg
        dW = np.dot(self.x.T, dout) # 行列積(乗算)ノードの逆伝播 = 重みの勾配(偏微分)の逆伝播
        db = np.sum(dout, axis=0) # 加算ノードの逆伝播 = 出力値の勾配(偏微分)の和
        self.grads[0][...] = dW # 重み勾配の更新 ※self.grads[0] = dW も同じだが[...]だと深いコピーになる
        self.grads[1][...] = db # バイアス勾配の更新 ※self.grads[0] = dW も同じだが[...]だと深いコピーになる
        return dx

# --------------------------------------
# ソフトマックス&ロス関数
# --------------------------------------
class SoftmaxWithLoss:
    def __init__(self):
        self.params = []
        self.grads  = []
        self.y = None # output of softmax
        self.t = None # teaching data label

    def forward(self, x, t):
        self.t = t
        self.y = softmax(x)

        # if teaching data label is one-hot vector
        # then convert to answer data index
        if self.t.size == self.y.size:
            self.t = self.t.argmax(axis=1) # argmax 配列で一番大きい要素の「インデックス（順番）」を返す

        loss = cross_entropy_error(self.y, self.t)
        return loss

    def backward(self, dout=1):
        batch_size = self.t.shape[0]

        dx = self.y.copy()
        dx[np.arange(batch_size), self.t] -= 1
        dx *= dout
        dx = dx / batch_size

        return dx
