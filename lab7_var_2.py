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
noise = rng.normal(0, 0.15, N)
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

#Plot 
mosaic = [
    ["time", "time"],
    ["spec", "rmse"],
    ["spec", "hist"],
        ]
fig, axs = plt.subplot_mosaic(mosaic, figsize=(13, 9), layout="constrained")
fig.suptitle("Результати спектрального аналізу сигналу (Варіант №2)", fontsize=14, fontweight="bold")
#Base signal
M1, M2 = 4, 12
xr_1 = idft_approx(x_fft, M1)
xr_2 = idft_approx(x_fft, M2)
xr_opt = idft_approx(x_fft, M_opt)
axs["time"].plot(t_array, x, linestyle="-", linewidth=0.8, color="gray", alpha=0.6, zorder=1,
                 label="Виміри датчика (зі шумом)")
axs["time"].plot(t_array, xr_1, linestyle="--", linewidth=1.6, color="tab:red", zorder=2,
                 label=f"$M_1 = {M1}$ (RMSE = {rmse_arr[M1 - 1]:.2f} В)")
axs["time"].plot(t_array, xr_2, linestyle="-.", linewidth=1.6, color="tab:orange", zorder=3,
                 label=f"$M_2 = {M2}$ (RMSE = {rmse_arr[M2 - 1]:.2f} В)")
axs["time"].plot(t_array, xr_opt, linestyle="-", linewidth=2.0, color="tab:blue", zorder=4,
                 label=f"$M_{{opt}} = {M_opt}$ (RMSE = {rmse_arr[M_opt - 1]:.2f} В)")

axs["time"].set_title("Часова область: виміряний сигнал та апроксимація рядом Фур'є")
axs["time"].set_xlabel("Час $t$, с")
axs["time"].set_ylabel("Напруга $U$, В")
axs["time"].legend(loc="upper right", ncol=2, frameon=True)

#Amplitude - frequancy 

A_ar = np.abs(x_fft[: N // 2 + 1]) / N
A_ar[1:-1] *= 2
fr= N / T
freqs = np.arange(N // 2 + 1) * (1 / T)

k_main = int(np.argmax(A_ar[1:])) + 1
f_main, a_main = freqs[k_main], A_ar[k_main]

axs["spec"].bar(freqs,A_ar, color="lightblue", width=1, edgecolor='black', linewidth=0.5)
axs["spec"].set_xlim(-1, fr//2 + 1)
axs["spec"].set_ylim(0, A_ar.max()*1.2)
axs["spec"].set_title(f"Амплітудний спектр сигналу (0-{int(fr // 2)} Гц)")
axs["spec"].set_xlabel("Частота $f$, Гц")
axs["spec"].set_ylabel("Амплітуда $A$, В")

axs["spec"].annotate(
    f"$f_1 = {f_main:.0f}$ Гц\n($A = {a_main:.2f}$ В)",
    xy=(f_main, a_main),
    xytext=(f_main + 16, a_main * 0.92),
    arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
    fontweight="bold",
                    )
text = (
    f"Верифікація та швидкодія (N = {N_test}):\n"
    f"• Збіг ДПФ з np.fft.fft: {dft_mark}\n"
    f"• Збіг ШПФ з np.fft.fft: {fft_mark}\n"
    f"• Час ДПФ: {t_direct:.2f} мс | ШПФ: {t_fft:.2f} мс\n"
    f"• Прискорення ШПФ: {t_direct / t_fft:.2f}×"
        )

axs["spec"].text(
    0.95, 0.95, text,
    transform=axs["spec"].transAxes,
    horizontalalignment="right",
    verticalalignment="top",
    fontsize=9,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="lightgray", alpha=0.92),
                )

# RMSE curve
M_values = np.arange(1, N // 2 + 1)
axs["rmse"].plot(M_values, rmse_arr, color="tab:blue", linewidth=1.8, label="RMSE(M)")
axs["rmse"].axhline(rmse_max, color="crimson", linestyle="--", linewidth=1.3, label=f"Поріг ({rmse_max:.2f} В)")
axs["rmse"].scatter([M_opt], [rmse_arr[M_opt - 1]], color="crimson", zorder=5, s=45)
axs["rmse"].set_yscale("log")
axs["rmse"].set_title("Похибка апроксимації залежно від кількості гармонік")
axs["rmse"].set_xlabel("Кількість гармонік $M$")
axs["rmse"].set_ylabel("RMSE, В (log)")
axs["rmse"].legend(loc="lower left", frameon=True)

axs["rmse"].annotate(
    f"$M_{{opt}} = {M_opt}$\n(RMSE = {rmse_arr[M_opt - 1]:.4f} В)",
    xy=(M_opt, rmse_arr[M_opt - 1]),
    xytext=(M_opt + 16, 1e-4),
    arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
    color="crimson",
    fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="mistyrose", edgecolor="crimson", alpha=0.85),
)

#Histogram
e = x - xr_opt
mu_e, sigma_e = np.mean(e), np.std(e)
e_grid = np.linspace(e.min() - 0.05, e.max() + 0.05, 200)
norm = (1.0 / (sigma_e * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((e_grid - mu_e) / sigma_e) ** 2)

axs["hist"].hist(e, bins=18, density=True, color="deepskyblue", edgecolor="white", alpha=0.85, label="Залишки $e$")
axs["hist"].plot(e_grid, norm, color="crimson", linewidth=2.0, label=f"$N(0, {sigma_e:.2f}^2)$")
axs["hist"].set_title(f"Розподіл залишків при $M_{{opt}} = {M_opt}$")
axs["hist"].set_xlabel("Залишок $e$, В")
axs["hist"].set_ylabel("Щільність")
axs["hist"].legend(loc="upper right", frameon=True)

#Fig_saving
fig.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")
plt.show()