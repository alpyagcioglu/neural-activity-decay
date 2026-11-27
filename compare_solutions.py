import numpy as np
import matplotlib.pyplot as plt

n_neurons = 100
steps = 500
tau = 10
dt = 0.1
E = []

r0 = np.random.normal(0 , 1, n_neurons)
r = r0.copy()
r_values = [r0.copy()]
analytical_r_values = []
t_values = dt * np.arange(0,steps, 1)

for i in range(steps - 1):
    r = r - dt / tau * r
    r_values.append(r)

for i in range(steps):
    r = r0 * np.exp(-(t_values[i]) / tau )
    analytical_r_values.append(r)

for i in range(steps):
    e = np.abs(r_values[i] - analytical_r_values[i])
    E.append(e)


euler_matrix = np.array(r_values)
analytical_matrix = np.array(analytical_r_values)
error_matrix = np.array(E)

plt.plot(t_values, euler_matrix[:, 1], label='Euler')
plt.plot(t_values, analytical_matrix[:, 1], label='Analytical')
plt.xlabel('Time')
plt.ylabel('Neural Activity')
plt.title('Euler and Analytical Neural Activity Comparison')

plt.legend()
plt.show()

plt.figure()
plt.plot(t_values, error_matrix[:, 1], label='Error')
plt.xlabel('Time')
plt.ylabel('Error')
plt.title('Absolute Error Over Time')
plt.legend()
plt.show()