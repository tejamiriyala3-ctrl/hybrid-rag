# Neural networks

## The neuron

A neuron computes a weighted sum of its inputs, adds a bias and passes the result through an activation function. The weighted sum is the same dot product used by linear and logistic regression. The activation function adds a bend: without it, a stack of neurons would still compute only a straight-line function, however many there were.

Common activation functions are the sigmoid, which squeezes any number into the range from 0 to 1, the hyperbolic tangent, which squeezes into minus 1 to 1, and the rectified linear unit, ReLU, which returns zero for negative inputs and the input itself otherwise. ReLU is cheap to compute and is the usual choice inside a network.

## Layers

Neurons are arranged in layers. The input layer holds the features, one or more hidden layers compute intermediate features, and the output layer produces the prediction. The forward pass feeds an example through the layers in order to obtain the prediction. A network with several hidden layers is called deep, which is where the term deep learning comes from.

## Training

A network is trained like any other model with the three building blocks: a loss function that scores the predictions, the criterion of making the total loss small, and a routine, which is gradient descent in one of its variants. Each weight needs its own gradient, and backpropagation computes all of them efficiently by applying the chain rule from the output layer back to the input layer.

Data is fed in mini-batches. One pass over all the training examples is an epoch, and training usually takes many epochs. The loss of a network is not convex, so the result depends on the starting weights, which are set to small random numbers.

## Practical problems

Networks have many parameters, so they overfit easily. Remedies include more data, a smaller network, regularisation and early stopping, which halts training when the loss on a validation set stops improving.

Another known problem is vanishing gradients. With the sigmoid, the slope is close to zero for large inputs, and multiplying many small slopes through many layers makes the gradients of the early layers almost zero, so those layers barely learn. ReLU, which has a slope of 1 for positive inputs, and careful initialisation reduce the problem.
