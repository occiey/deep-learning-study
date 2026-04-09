# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 親ディレクトリのファイルをインポートするための設定
import numpy as np
from common.functions import softmax, cross_entropy_error
from common.gradient import numerical_gradient


# simpleNetというモデル
class simpleNet:
    def __init__(self):
        # 重みの初期化
        self.W = np.random.randn(2,3) # 2行3列の重みをランダムに生成(初期化)

    # 予測
    def predict(self, x):
        a = np.dot(x, self.W) # 入力値x(0.6, 0.9)と2行3列の重みのベクトルを内積する
        # 出力層におけるソフトマックス関数の適用
        # 予測で得たベクトルの内積(行列)を0〜1の範囲で確立を返す
        y = softmax(a)
        return y
    
    # 微分勾配を適用させる関数(損失関数)
    def loss(self, x, t):
        # 予測: 入力値と重みのベクトルを内積
        y = self.predict(x)
        # 損失関数　交差エントロピー誤差
        # 0〜1の範囲に変換した確立と、正解ラベルとの誤差を算出
        loss = cross_entropy_error(y, t)
        return loss

x = np.array([0.6, 0.9])
t = np.array([0, 0, 1])

net = simpleNet()

# def f(W):
#     return net.loss(x, t)

f = lambda w: net.loss(x, t)
dW = numerical_gradient(f, net.W) # 損失関数に対して2行3列の重み数値を適用して微分勾配させる

print(dW)
