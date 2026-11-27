## Overview

This project simulates the decay of neural activity over time in a population of 100 independent neurons.

The system is described by the following differential equation:

$$
\tau \dot{\mathbf{r}}(t) = -\mathbf{r}(t)
$$

Where:

- $\mathbf{r}(t)$ = The neural activity vector containing the activities of all 100 neurons at time $t$.
- $\dot{\mathbf{r}}(t)$ = The rate of change of the neural activity vector with respect to time.
- $\tau$ = The time constant that determines how quickly neural activity decays.
- $-\mathbf{r}(t)$ = The decay (leak) term, which drives neural activity toward zero.

## Mathematical Model

We use this model to represent how neural activity can decay after stimulation when no additional input is provided.

We describe this behavior using a simplified first-order differential equation:

$$
\tau \dot{\mathbf{r}}(t) = -\mathbf{r}(t)
$$

Rearranging the equation gives:

$$
\dot{\mathbf{r}}(t) = -\frac{\mathbf{r}(t)}{\tau}
$$

From this equation, we can observe that the rate of change of each neuron's activity has the opposite sign to its current activity. Therefore, the activity of each neuron approaches zero over time.

In our simplified model, we have 100 independent neurons. They all share the same time constant $\tau$, while their initial activities are independently sampled from a standard Gaussian distribution:

$$
r_i(0) \sim \mathcal{N}(0,1)
$$

Since the neurons have no recurrent connections or external inputs, each neuron's activity evolves independently according to the same decay equation.

## Analytical Solution
If we tried to analyze it directly from differential equation it would've been impossible because our equation is:

$$
\frac{dr}{dt}=-\frac{r(t)}{\tau}
$$


If we say initial activity $r(0)=10$

Time constant $\tau=10$

But this does not tell us how much is the activity at $t=5$. Thats because as activity decreases rate of change is also changing.

To solve this problem, we are using mathematical methods for solving this differential equation.

Starting from the differential equation:

$$
\tau \frac{dr_i}{dt} = -r_i(t)
$$

Separating the variables:

$$
\frac{1}{r_i} \, dr_i = -\frac{1}{\tau} \, dt
$$

Integrating both sides:

$$
\int \frac{1}{r_i} \, dr_i
=
-\frac{1}{\tau} \int dt
$$

We obtain:

$$
\ln|r_i| = -\frac{t}{\tau} + C
$$

Exponentiating both sides:

$$
|r_i| = e^C e^{-t/\tau}
$$

Absorbing the constant and the sign into a new constant A:

$$
r_i(t) = A e^{-t/\tau}
$$

Applying the initial condition at t = 0:

$$
r_i(0) = A
$$

Therefore, the analytical solution is:

$$
r_i(t) = r_i(0)e^{-t/\tau}
$$

Since we can solve our differential equation analytically, we can calculate the neural activity at any time.

However, a Continuous-Time Recurrent Neural Network (CTRNN) has more complex dynamics, often described by:

$$
\tau_i \frac{dx_i}{dt} = -x_i(t) + \sum_j W_{ij}\sigma(x_j(t)) + I_i(t)
$$

Where:

- $x_i(t)$ represents the state of neuron $i$.
- $W_{ij}$ represents the recurrent connection strength from neuron $j$ to neuron $i$.
- $\sigma$ is a nonlinear activation function.
- $I_i(t)$ represents external input to neuron $i$.

Because of the recurrent connections and nonlinear activation functions, such systems generally cannot be solved analytically.

Therefore, numerical methods such as **Forward Euler** are used to approximate their solutions over time.

## Forward Euler Method

We start with the definition of the derivative:

$$
\frac{d\mathbf{r}(t)}{dt}
=
\lim_{\Delta t \to 0}
\frac{\mathbf{r}(t+\Delta t)-\mathbf{r}(t)}{\Delta t}
$$

For a small but finite time step $\Delta t$, we approximate the derivative as:

$$
\frac{d\mathbf{r}(t)}{dt}
\approx
\frac{\mathbf{r}(t+\Delta t)-\mathbf{r}(t)}{\Delta t}
$$

Rearranging the equation:

$$
\mathbf{r}(t+\Delta t)
\approx
\mathbf{r}(t)+\Delta t\frac{d\mathbf{r}(t)}{dt}
$$

From our mathematical model, we know that:

$$
\frac{d\mathbf{r}(t)}{dt}
=
-\frac{\mathbf{r}(t)}{\tau}
$$

Substituting this into the approximation:

$$
\mathbf{r}(t+\Delta t)
\approx
\mathbf{r}(t)-\frac{\Delta t}{\tau}\mathbf{r}(t)
$$

Using discrete time-step notation:

$$
\mathbf{r}_n = \mathbf{r}(t_n)
$$

$$
\mathbf{r}_{n+1} \approx \mathbf{r}(t_n+\Delta t)
$$

We obtain the Forward Euler update rule:

$$
\boxed{
\mathbf{r}_{n+1}
=
\mathbf{r}_n-\frac{\Delta t}{\tau}\mathbf{r}_n
}
$$

Starting from the initial activity vector $\mathbf{r}_0$, we repeatedly apply this update rule to approximate the neural population activity at successive time steps.

## Numerical Error and Results

### Why Do the Analytical and Euler Solutions Differ?

The analytical solution accounts for the continuous change in neural activity, whereas the Forward Euler method approximates the derivative using small, discrete time steps.

At each step, Euler assumes that the rate of change remains constant over the interval $\Delta t$.

For example, consider a single neuron with:

$$
r(0)=10,\qquad \tau=10,\qquad \Delta t=1
$$

The analytical solution at $t=1$ is:

$$
r(1)=10e^{-1/10}\approx9.0484
$$

Using Forward Euler:

$$
r_1=10+1\left(-\frac{10}{10}\right)=9
$$

Therefore, the absolute error after the first step is:

$$
E_1=|9.0484-9|=0.0484
$$

Euler slightly overestimates the decrease in activity because it uses the derivative at the beginning of each time step.

Using smaller time steps generally improves the accuracy of the approximation.

### Simulation Setup

We simulated a population of 100 independent neurons using the following parameters:

- Number of neurons: 100
- Time constant: $\tau=10$
- Time step: $\Delta t=0.1$
- Number of time points: 100
- Initial activities: $r_i(0)\sim\mathcal{N}(0,1)$

Both methods use the same initial activity vector to ensure a fair comparison.

The simulation produces two matrices of shape $(500,100)$, where rows represent time points and columns represent individual neurons.

### Error Calculation

To compare the solutions, we calculate the absolute error for each neuron at each time point:

$$
E_i(t_n)=|r_i^{Euler}(t_n)-r_i^{Analytical}(t_n)|
$$

The analytical solution can be written as:

$$
r_i^{Analytical}(t_n)=r_i(0)e^{-n\Delta t/\tau}
$$

The Euler approximation after $n$ steps is:

$$
r_i^{Euler}(t_n)=r_i(0)\left(1-\frac{\Delta t}{\tau}\right)^n
$$

Therefore:

$$
E_i(t_n)=|r_i(0)|\left|e^{-n\Delta t/\tau}-\left(1-\frac{\Delta t}{\tau}\right)^n\right|
$$

### Understanding the Error Curve

At $t=0$, both methods start with exactly the same activity, so the error is zero.

During the initial time steps, small numerical errors accumulate because Euler approximates the continuously changing derivative using discrete steps.

However, both solutions approach zero as time increases. Consequently, their absolute difference eventually decreases.

This produces an error curve that initially rises, reaches a maximum, and then gradually approaches zero.

For our parameters, the maximum absolute error occurs around $t=10$.

With 500 time points and a time step of 0.1, our simulation covers t = 0 to t = 49.9. This allows us to observe both the initial increase and the subsequent decrease in absolute numerical error.

Extending the simulation to a longer duration would also reveal the decreasing part.

### Conclusion

The results demonstrate that Forward Euler can approximate the analytical solution of a simple neural decay model.

Although the Euler method introduces numerical errors, its accuracy can be improved by reducing the time step.

This simulation provides a foundation for studying more complex neural dynamics, including recurrent neural networks, where analytical solutions may not be available.