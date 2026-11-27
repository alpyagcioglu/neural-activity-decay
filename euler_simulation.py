import numpy as np
import matplotlib.pyplot as plt

n_neurons = 100
steps = 100
tau = 10
dt = 0.1


r0 = np.random.normal(0 , 1, n_neurons)
r = r0.copy()
r_values = [r0.copy()]
t_values = dt * np.arange(0,steps, 1)

for i in range(steps - 1):
    r = r - dt / tau * r
    r_values.append(r)

r_matrix = np.array(r_values)
plt.plot(t_values, r_matrix)
plt.xlabel('Time')
plt.ylabel('Neural Activity')
plt.title('Euler Simulation')
plt.show()
