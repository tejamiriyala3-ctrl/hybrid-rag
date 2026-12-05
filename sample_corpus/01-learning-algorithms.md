# What a learning algorithm is

A learning algorithm is a recipe that turns examples into a model. You give it a set of examples, each with the right answer attached, and it returns a function that can guess the answer for new inputs it has never seen. The model is the function. The learning algorithm is the procedure that found it.

## The three building blocks

Almost every learning algorithm, from a straight-line fit to a deep network, is made of the same three parts.

1. A loss function. This is a formula that scores how wrong the model is on the examples. A small loss means the model's guesses are close to the right answers. Different problems use different losses: squared error for predicting numbers, cross-entropy for predicting classes.
2. An optimization criterion. This is the rule that says what to do with the loss. It is usually "find the model parameters that make the total loss as small as possible", often with an extra penalty to keep the model simple.
3. An optimization routine. This is the method used to actually find those parameters. It can be a closed formula, or a step-by-step search such as gradient descent.

If you can name the loss, the criterion and the routine, you understand how a learning algorithm works. Changing one block while keeping the others gives you a different algorithm.

## Explicit and implicit optimization

Sometimes the best parameters can be written as a formula and computed in one go. This is called explicit optimization, or a closed-form solution. Ordinary linear regression with squared loss is the classic example: the answer comes straight out of a matrix equation.

Most models have no such formula. For them the algorithm starts from a guess and improves it again and again until the loss stops falling. This is implicit optimization. Logistic regression and neural networks are trained this way, usually with gradient descent.

## Training and testing

The examples used to find the parameters are the training set. To learn whether the model works on new data, keep some examples aside and never train on them. This held-out part is the test set. A model that does well on the training set but badly on the test set has memorised its examples instead of learning the pattern.
