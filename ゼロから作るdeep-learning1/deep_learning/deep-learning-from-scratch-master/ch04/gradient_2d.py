# coding: utf-8
# cf.http://d.hatena.ne.jp/white_wheels/20100327/p3
import numpy as np
import matplotlib.pylab as plt
from mpl_toolkits.mplot3d import Axes3D

# 微分勾配計算
def _numerical_gradient_no_batch(f, x):
    h = 1e-4  # 0.0001
    grad = np.zeros_like(x)
    
    for idx in range(x.size):
        tmp_val = x[idx]

        # f(x+h)の計算
        x[idx] = tmp_val + h # x[idx]にh(0.001)を加算して代入
        fxh1 = f(x)  # f(x+h)
        
        # f(x-h)の計算
        x[idx] = tmp_val - h # x[idx]にh(0.001)を減算して代入
        fxh2 = f(x)  # f(x-h)
        grad[idx] = (fxh1 - fxh2) / (2*h)
        
        x[idx] = tmp_val  # 値を元に戻す
        
    return grad

# Xの数だけ微分勾配適用
def numerical_gradient(f, X):
    # X:[[x0,x1],[x0,x1],[x0,x1],[x0,x1]...]
    if X.ndim == 1:
        return _numerical_gradient_no_batch(f, X)
    else:
        grad = np.zeros_like(X) # Xと同じ形状で0埋め
        for idx, x in enumerate(X):
            grad[idx] = _numerical_gradient_no_batch(f, x) # 関数fに対してxの値で微分(微分勾配)計算し、値を返す
        return grad


def function_2(x):
    # xが1次元のとき
    if x.ndim == 1:
        return np.sum(x**2)
    # xが2次元のとき
    else:
        return np.sum(x**2, axis=1) # x0*x0 + x1*x1


def tangent_line(f, x):
    d = numerical_gradient(f, x)
    print(d)
    y = f(x) - d*x
    return lambda t: d*t + y


if __name__ == '__main__':
    x0 = np.arange(-2, 2.5, 0.25) # -2〜2.5の範囲を0.25刻みでnp配列生成 => [-2 -1.75 ... 0 ... 2 2.25]
    x1 = np.arange(-2, 2.5, 0.25) # -2〜2.5の範囲を0.25刻みでnp配列生成 => [-2 -1.75 ... 0 ... 2 2.25]
    X, Y = np.meshgrid(x0, x1) # x0,とx1に対応する格子座標XとYを生成(2次元) => X:[[-2...2.25]...] Y:[[-2...-2]...]
    
    X = X.flatten() # 格子座標Xを1次元配列化 => X:[-2...2.25...-2...2.25]
    Y = Y.flatten() # 格子座標Yを1次元配列化 => Y:[-2...-2...2.25...2.25]
    
    # np.array([X, Y]) => X(np配列)とY(np配列)を1つの配列に格納 => [[x0 x0 x0...],[x1 x1 x1...]]
    # np.array([X, Y]).T => 行と列を入れ替え(転置行列)。格子座標x0,x1のペアの二次元配列を生成 => [[x0,x1],[x0,x1],[x0,x1],[x0,x1]...]
    grad = numerical_gradient(function_2, np.array([X, Y]).T) # x0,x1を偏微分したペア(勾配)を返す => [[x0',x1'],[x0',x1'],[x0',x1'],[x0',x1']...]
    grad = grad.T # x0',x1'の(ペア)勾配をx0'とx1'の軸に戻す
    
    # plt.figure()
    # plt.quiver(X, Y, -grad[0], -grad[1],  angles="xy",color="#666666")
    # plt.xlim([-2, 2])
    # plt.ylim([-2, 2])
    # plt.xlabel('x0')
    # plt.ylabel('x1')
    # plt.grid()
    # plt.draw()
    # plt.show()
