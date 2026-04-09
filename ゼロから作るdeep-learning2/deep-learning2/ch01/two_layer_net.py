
import numpy as np
from common.layers import Affine, Sigmoid, SoftmaxWithLoss


# ２層ネット
class TwoLayerNet:
  def __init__(self, input_size, hidden_size, output_size):
    I, H, O = input_size, hidden_size, output_size

    # 重みとバイアスの初期化
    W1 = 0.01 * np.random.randn(I,H) # 平均0、分散1（標準偏差1）の正規分布（標準正規分布）に従う乱数
    b1 = np.zeros(H)
    W2 = 0.01 * np.random.randn(H,O)
    b2 = np.zeros(O)

    # レイヤ関数のリスト化
    self.layers = [
      Affine(W1, b1),
      Sigmoid(),
      Affine(W2, b2)
    ]
    self.loss_layer = SoftmaxWithLoss()

    # すべての重みと勾配をリストにまとめる
    self.params, self.grads = [], []
    for layer in self.layers:
      self.params += layer.params
      self.grads += layer.grads

  def predict(self, x):
    for layer in self.layers:
      x = layer.forward(x) # 各レイヤ層にxを入れてxに更新することで、各層を順伝播する
    return x

  def forward(self, x, t):
    score = self.predict(x)
    loss  = self.loss_layer.forward(score, t)
    return loss

  def backward(self, dout=1):
    dout = self.loss_layer.backward(dout)
    for layer in reversed(self.layers):
      dout = layer.backward(dout) # 各レイヤ層にxを入れてxに更新することで、各層を順伝播する
    return dout