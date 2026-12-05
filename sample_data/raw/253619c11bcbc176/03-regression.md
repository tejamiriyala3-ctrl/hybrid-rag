# Linear and logistic regression

## Linear regression

Linear regression predicts a number, such as the price of a flat. The model multiplies each input feature by a weight, adds the results together and adds a constant called the bias. With features x1 and x2 the prediction is w1 times x1 plus w2 times x2 plus b.

The weights are chosen to make the squared loss small. For each training example, subtract the prediction from the true value and square the difference. Squaring makes every error positive and punishes large errors much more than small ones. The loss is the average of these squares. Because squared error with a linear model has a closed-form solution, the best weights can be computed directly with a matrix formula, with no search needed.

Squared loss is sensitive to outliers. One example with a huge error can dominate the sum and drag the line towards it.

## Logistic regression

Despite its name, logistic regression is used for classification, for example to decide whether an email is spam. It starts exactly like linear regression and computes a weighted sum of the features. That sum can be any number, so it is passed through the sigmoid function, which squeezes any number into the range between 0 and 1. The result is read as the probability that the example belongs to the positive class.

## Why the loss is cross-entropy

The weights of a logistic regression are chosen by maximum likelihood: pick the weights that make the observed labels as probable as possible. Multiplying many probabilities together gives tiny numbers, so we take the logarithm, which turns the product into a sum. This is the log-likelihood.

Training routines such as gradient descent minimise a quantity, they do not maximise one. So we flip the sign and minimise the negative log-likelihood. Maximising the log-likelihood and minimising its negative give exactly the same weights. The negative log-likelihood of a yes-or-no label is called the binary cross-entropy loss.

Unlike linear regression, logistic regression has no closed-form solution. Its weights must be found with an iterative method such as gradient descent.
