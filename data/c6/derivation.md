# C6 | Backpropagation

Each row of X contains the same 54 features used for C5. The hidden layer has 32 tanh units. A single sigmoid output estimates the probability of a matching job family. The probability is uncalibrated. The decision threshold is 0.5.

For a batch of m rows define A = XW + b, H = tanh(A), z = Hv + c and p = sigmoid(z). Convert signed labels to targets u = (y + 1)/2.

Mean binary cross-entropy is L = -sum[u log(p) + (1-u) log(1-p)] / m.
The code computes the equivalent mean of log(1 + exp(-y z)) using logaddexp to avoid overflow.

1. dL/dp = (p-u) / [m p (1-p)]. The sigmoid derivative is dp/dz = p(1-p).
2. The chain rule gives g = dL/dz = (dL/dp)(dp/dz) = (p-u)/m.
3. For the output layer dL/dv = H transpose times g and dL/dc = sum(g).
4. The hidden gradient dL/dH is the outer product of g and v. Elementwise, dH/dA = 1-H squared. Therefore D = dL/dA = (g outer v) elementwise multiplied by (1-H squared).
5. For the input layer dL/dW = X transpose times D and dL/db = column sums of D.
6. Compute all gradients before subtracting 0.05 times each gradient from its parameter.

The 32-unit layer limits model size while allowing nonlinear interactions. The scaled checkpoint maximises validation macro-F1 over 80 epochs, breaking ties by accuracy then earlier epoch. The unscaled comparison uses that same epoch count. Training seconds cover minibatch updates and shuffling up to the selected epoch, excluding evaluation and search overhead. Timings vary. Compare train and validation macro-F1 to assess overfitting. The two loss scales differ.
