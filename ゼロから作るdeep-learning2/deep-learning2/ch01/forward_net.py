import numpy as np

# シグモイド関数
class Sigmoid:
  def __init__(self):
    self.params = []

  def forward(self, x):
    return 1 / (1 + np.exp(-x))


# 全結合関数
class Affine:
  def __init__(self, W, b):
    self.params = [W, b]

  def forward(self, x):
    W, b  = self.params
    return np.dot(x, W) + b # np.dot()行列の積


# ２層ネット
class TwoLayerNet:
  def __init__(self, input_size, hidden_size, output_size):
    I, H, O = input_size, hidden_size, output_size

    # 重みとバイアスの初期化
    W1 = np.random.randn(I,H) # 平均0、分散1（標準偏差1）の正規分布（標準正規分布）に従う乱数
    b1 = np.random.randn(H)
    W2 = np.random.randn(H,O)
    b2 = np.random.randn(O)

    # レイヤ関数のリスト化
    self.layers = [
      Affine(W1, b1),
      Sigmoid(),
      Affine(W2, b2)
    ]

    # すべての重みとバイアスをリストにまとめる
    self.params = []
    for layer in self.layers:
      self.params += layer.params

  def predict(self, x):
    for layer in self.layers:
      x = layer.forward(x) # 各レイヤ層にxを入れてxに更新することで、各層を順伝播する
    return x


if __name__ == '__main__':
    x = np.random.randn(10, 2)
    model = TwoLayerNet(2, 4, 3) # TwoLayerNet(x.shpe[1](入力)の数, 隠れ層のニューロン数、出力結果の数)
    s = model.predict(x)

