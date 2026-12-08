import numpy as np

import matplotlib.pyplot as plt

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

T,N=1,256
t_array=np.linspace(0, T, N, endpoint=False)

rng = np.random.default_rng(seed=2)
noise = rng.normal(0, 0.15, 256)
ideal_x = np.maximum(0, 5.0 * np.sin(2 * np.pi * 4 * t_array))
x = ideal_x + noise
np.savez("signal_data.npz", t=t_array, x=x)
load = np.load("signal_data.npz")
print(load["t"][np.r_[0:20,-3:0]], "\n\n", load["x"][0:20])


def dft_matrix(x: np.ndarray) -> np.ndarray:
    """Еталон векторизованого прямого ДПФ без циклів (через Broadcasting)."""
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X: np.ndarray, M: int) -> np.ndarray:
    """Відновлення дійсного сигналу за першими M гармоніками."""
    # TODO: 1. Створити нульовий комплексний масив X_trunc такої ж форми, як X
    
    # TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
    
    # TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)
    
    pass
    
    def fft_recursive(x: np.ndarray) -> np.ndarray:
        """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
        # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
        pass