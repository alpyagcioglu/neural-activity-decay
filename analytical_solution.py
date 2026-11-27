
import numpy as np
import matplotlib.pyplot as plt

n_neurons = 100
tau = 10
dt = 0.1
steps = 100

r0 = np.random.normal(0,1 ,n_neurons)
r = r0
r_values = []
t_values = dt * np.arange(0, steps, 1)

for i in range(steps):
    r = r0 * np.exp(-(t_values[i]) / tau )
    r_values.append(r)

r_matrix = np.array(r_values)

plt.plot(t_values, r_matrix)
plt.xlabel('Time')
plt.ylabel('Neural Activity')
plt.title('Analytical Solution')
plt.show()
