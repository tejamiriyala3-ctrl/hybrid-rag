# Gradient descent and its variants

## The basic idea

Gradient descent finds good parameters by taking small steps downhill on the loss. Picture the loss as a landscape, with the parameters as your position. At each step, compute the gradient, which points in the direction where the loss rises fastest, and move the parameters a little in the opposite direction.

The update rule is: new weights equal old weights minus the learning rate times the gradient. The learning rate sets the size of each step. If it is too large, the steps overshoot and the loss bounces around or even grows. If it is too small, training crawls and may take far too long.

## Convexity

On a convex loss, which is shaped like a smooth bowl, there is only one valley, and gradient descent with a sensible learning rate reaches the bottom. Every local minimum is also the global minimum. The loss of a neural network is not convex. It has many valleys, ridges and flat regions, so the point where training ends depends on where it started.

## Epochs and mini-batches

One full pass over all the training examples is an epoch. Computing the gradient on the whole data set for every step is exact but slow when there are millions of rows. Mini-batch stochastic gradient descent, or mini-batch SGD, computes the gradient on a small random batch of examples instead. Each step is cheap and slightly noisy, and many steps fit in each epoch.

## Backpropagation

A neural network is a chain of simple functions. Backpropagation computes the gradient of the loss with respect to every weight by applying the chain rule from the output backwards through the layers, reusing the work of the later layers for the earlier ones. It makes gradient descent practical for large networks.

## Making the steps smarter

- Momentum remembers the previous movement and keeps part of it in the next step. This smooths out zigzagging across a narrow valley and speeds up travel along it.
- Adagrad gives each parameter its own learning rate, which shrinks for parameters that have received large gradients. It helps when some parameters have much larger gradients than others, but the rate can shrink too far.
- RMSprop fixes that by averaging recent squared gradients instead of adding up all of them, so the learning rate does not die out.
- Adam combines momentum with RMSprop's scaling. It is the common default for training neural networks.
