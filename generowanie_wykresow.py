import matplotlib.pyplot as plt
import numpy as np
import funkcje



w1 = np.load("data/wykres1_dane.npy")
w2 = np.load("data/wykres2_dane.npy")

fig, axs = plt.subplots(1, 2, figsize = (15, 5))

axs[0].plot(w1[0, :], w1[1, :], label = 'Estymator CMCE', color = 'blue')
axs[0].plot(w1[0, :], w1[2, :], label = 'Estymator SE', color = 'red')
axs[0].plot(w1[0, :], w1[3, :], label = 'Estymator AE', color = 'green')
axs[0].plot(w1[0, :], w1[4, :], label = 'Estymator CVE', color = 'orange')
axs[0].grid()
axs[0].set_xlabel('Zmienność')
axs[0].set_ylabel('Wariancja')
axs[0].set_ylim(-0.00005, 0.00085)
axs[0].legend()

axs[1].plot(w2[0, :], w2[1, :], label = 'Estymator CMCE', color = 'blue')
axs[1].plot(w2[0, :], w2[2, :], label = 'Estymator SE', color = 'red')
axs[1].plot(w2[0, :], w2[3, :], label = 'Estymator AE', color = 'green')
axs[1].plot(w2[0, :], w2[4, :], label = 'Estymator CVE', color = 'orange')
axs[1].grid()
axs[1].set_xlabel('Stopa procentowa')
axs[1].set_ylim(-0.00005, 0.00085)
axs[1].legend()

fig.savefig('wykres1', dpi=300, bbox_inches="tight")


fig, axs = plt.subplots(1, 2, figsize = (15, 5))

axs[0].plot(w1[0, :], w1[5, :], label = 'Korelacja zmiennych antytetycznych', color = 'green')
axs[0].plot(w1[0, :], w1[6, :], label = 'Korelacja zmiennej głównej i kontrolnej', color = 'orange')
axs[0].grid()
axs[0].set_xlabel('Zmienność')
axs[0].set_ylabel('Korelacja')
axs[0].set_ylim(-0.8, 0.8)
axs[0].legend(loc = 'lower right')

axs[1].plot(w2[0, :], w2[5, :], label = 'Korelacja zmiennych antytetycznych', color = 'green')
axs[1].plot(w2[0, :], w2[6, :], label = 'Korelacja zmiennej głównej i kontrolnej', color = 'orange')
axs[1].grid()
axs[1].set_xlabel('Stopa procentowa')
axs[1].set_ylim(-0.8, 0.8)
axs[1].legend(loc = 'lower right')

fig.savefig('wykres2', dpi=300, bbox_inches="tight")


fig, axs = plt.subplots(1, 2, figsize = (15, 5))

axs[0].plot(w1[0, :], w1[7, :], color = 'black')
axs[0].grid()
axs[0].set_ylim(1.35, 4.85)
axs[0].set_xlabel('Zmienność')
axs[0].set_ylabel('Wartość opcji')

axs[1].plot(w2[0, :], w2[7, :], color = 'black')
axs[1].grid()
axs[1].set_ylim(1.35, 4.85)
axs[1].set_xlabel('Stopa procentowa')


fig.savefig('wykres3', dpi=300, bbox_inches="tight")