import numpy as np

import matplotlib.pyplot as plt

import timeit

# Глобальні налаштування стилю звіту
plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

#Base arrays
T, N = 1, 256
t_array = np.linspace(0, T, N, endpoint=False)
ideal_x = np.maximum(0, 5.0 * np.sin(2 * np.pi * 4 * t_array))

rng = np.random.default_rng(seed=2)
noise = rng.normal(0, 0.15, 256)
x = ideal_x + noise

#Checking out np.savez and np.load
np.savez("signal_data.npz", t=t_array, x=x)
with np.load("signal_data.npz") as load:
    print(f't_loaded==t?: {np.array_equal(t_array,load["t"])}',
      f'x_loaded==x?: {np.array_equal(x,load["x"])}')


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
    X_trunc= np.zeros_like(X,dtype=np.complex128)
    # TODO: 2. Перенести постійну складову X[0] та симетричні гармоніки [1:M+1] і [-M:]
    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1] 
    X_trunc[-M:] = X[-M:]
    # TODO: 3. Виконати обернене перетворення і повернути дійсну частину (np.real)
    N = X.size
    k = np.arange(N)
    n = k.reshape((N, 1))
    W_i = np.exp(2j * np.pi * k * n / N)
    return np.real(W_i @ X_trunc) / N
    
    
def fft_recursive(x: np.ndarray) -> np.ndarray:
    """Рекурсивний алгоритм ШПФ (Кулі — Тьюкі) для N = 2^p."""
    # TODO: Реалізувати базовий випадок (N <= 1) та рекурсивне розбиття на x[::2] і x[1::2]
    N = x.size
    if N<=1:
        return x.astype(np.complex128)
    
    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])
    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd

    return np.concatenate([even + factor, even - factor])


#Execution time comparison of DFT and FFT
T_1, N_test = 1, 1024
t_1024 = np.linspace(0, T_1, N_test, endpoint=False)
rng = np.random.default_rng(seed=2)
noise_2 = rng.normal(0, 0.15, N_test)
x_1024 = np.maximum(0, 5.0 * np.sin(2 * np.pi * 4 * t_1024)) + noise_2
t_direct = timeit.timeit(lambda: dft_matrix(x_1024),number=100) / 100 * 1000
t_fft = timeit.timeit(lambda: fft_recursive(x_1024),number=100) / 100 * 1000
print(f"Прискорення у {t_direct/t_fft:.4f}")
print(f"Mean time of FFT over 100 runs: {t_fft:.4f}ms")
print(f"Mean time of DFT over 100 runs: {t_direct:.4f}ms")
dft_x_t = dft_matrix(x_1024)
fft_x_t = fft_recursive(x_1024)
ideal = np.fft.fft(x_1024)
fft_mark = np.allclose(fft_x_t, ideal)
dft_mark = np.allclose(dft_x_t, ideal)
print(f'fft==np_fft?:{fft_mark}')
print(f'dft==np_fft?:{dft_mark}')


#RMSE
def rmse(x: np.ndarray, x_rec: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - x_rec) ** 2)))

x_fft = fft_recursive(x)
rmse_list = [rmse(idft_approx(x_fft, M), x) for M in range(1, N//2+1)]

rmse_arr = np.array(rmse_list)
rmse_max = 0.20
M_opt=np.where(rmse_arr <= rmse_max)[0][0]+1

