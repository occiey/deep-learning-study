# coding: utf-8
import sys, os
sys.path.append(os.pardir)  # 親ディレクトリのファイルをインポートするための設定
import numpy as np
import matplotlib.pyplot as plt
from dataset.mnist import load_mnist
from two_layer_net import TwoLayerNet

# データの読み込み
(x_train, t_train), (x_test, t_test) = load_mnist(normalize=True, one_hot_label=True)

# input_size:入力層のニューロン数 => この場合28x28の画像のピクセル数(784)がニューロンの数
# hidden_size:隠れそうのニューロン数 => 784が50に集約していく
# output_size:出力層のニューロン数 => この場合、0〜9の数字を予測するので10このニューロン数
network = TwoLayerNet(input_size=784, hidden_size=50, output_size=10)

iters_num = 10000  # 繰り返しの回数を適宜設定する
train_size = x_train.shape[0]
batch_size = 100
learning_rate = 0.1

train_loss_list = []
train_acc_list = []
test_acc_list = []

# 1エポックあたりのイタレーション数
# 全データ数をバッチサイズ(グループ数)で割った数
iter_per_epoch = max(train_size / batch_size, 1) 

for i in range(iters_num):
    # train_sizeの数値の範囲からランダムにbatch_size分取得(idxとして使う)
    batch_mask = np.random.choice(train_size, batch_size)
    # print(batch_mask.shape) # 100
    x_batch = x_train[batch_mask] # batch_maskのidxの画像を取得
    t_batch = t_train[batch_mask] # batch_maskのidxのラベルを取得
    
    # 勾配の計算
    # バッチグループに分けたxの数、分重みを内積した値
    #grad = network.numerical_gradient(x_batch, t_batch)
    grad = network.gradient(x_batch, t_batch) # 高速版
    
    # # パラメータの更新
    for key in ('W1', 'b1', 'W2', 'b2'):
        network.params[key] -= learning_rate * grad[key]
    
    # 損失を取得
    loss = network.loss(x_batch, t_batch)
    # 損失値をリストに格納
    train_loss_list.append(loss)
    
    # iがエポック数のとき
    if i % iter_per_epoch == 0:
        # 学習データの正解率を算出
        train_acc = network.accuracy(x_train, t_train)
        # テストデータの正解率を算出
        test_acc = network.accuracy(x_test, t_test)
        # 学習データの正解率をリストに格納
        train_acc_list.append(train_acc)
        # テストデータの正解率をリストに格納
        test_acc_list.append(test_acc)
        print("train acc, test acc | " + str(train_acc) + ", " + str(test_acc))

# グラフの描画
markers = {'train': 'o', 'test': 's'}
x = np.arange(len(train_acc_list))
plt.plot(x, train_acc_list, label='train acc')
plt.plot(x, test_acc_list, label='test acc', linestyle='--')
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0, 1.0)
plt.legend(loc='lower right')
plt.show()