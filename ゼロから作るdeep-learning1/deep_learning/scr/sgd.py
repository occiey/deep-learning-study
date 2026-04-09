import numpy as np
import os
import math
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pylab as plt

# サンプル関数
def func(x):
    return 1/20*x[0]**2 + x[1]**2

# 単純微分
def numerical_diff(f,x):
    h = 1e-4 # 0.0001
    return (f(x+h) - f(x-h)) / 2*h

# 微分勾配
def numerical_gradient(f, x):
    h = 1e-4
    grad = np.zeros_like(x) # xのshapeで0埋め => [0. 0.]
    for idx in range(x.size): # xのshape(size)分rangeで繰り替えす => 0〜1
        tmp_val = x[idx]
        
        # f(x+h)の計算
        x[idx] = tmp_val + h # x[idx]にh(0.001)を加算して代入    
        fxh1 = f(x)
        
        # f(x-h)の計算
        x[idx] = tmp_val - h
        fxh2 = f(x)

        grad[idx] = (fxh1 - fxh2) / (2*h)
        x[idx] = tmp_val # 値をもとに戻す
    return grad

if __name__ == '__main__':
    x_arr  = np.arange(-10.0, 10.0, 0.1)
    x0, x1 = np.meshgrid(x_arr, x_arr)
    x = np.stack([x0, x1])

    # 関数適用
    y = func(x)
    # 描画設定
    fig = plt.figure()
    ax = Axes3D(fig)
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    ax.set_zlabel("f(x0, x1)")

    # 関数描画
    ax.plot_wireframe(x0, x1, y)
    plt.show()

    # print(numerical_gradient(func, np.array([3.0, 4.0])))
    # print(numerical_gradient(func, np.array([0.0, 2.0])))
    # print(numerical_gradient(func, np.array([3.0, 0.0])))
    
