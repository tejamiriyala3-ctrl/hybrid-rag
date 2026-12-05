# Derivatives and gradients

## The derivative as a slope

The derivative of a function tells you how fast its output changes when its input changes a tiny amount. Geometrically it is the slope of the tangent line at a point. For the function f of x equal to x squared, the derivative is 2 times x. At x equal to 3 the slope is 6, so a small step to the right raises the function about six times as fast as the step is long. At x equal to 0 the slope is 0 and the curve is flat.

## Rules that are used constantly

- The derivative of a constant is 0.
- The power rule: the derivative of x to the power n is n times x to the power n minus 1. For x cubed it is 3 times x squared.
- A constant multiplies through: the derivative of 5 times f is 5 times the derivative of f.
- The derivative of a sum is the sum of the derivatives.
- The chain rule handles a function inside a function: the derivative of f of g of x is the derivative of f taken at g of x, multiplied by the derivative of g. For the square of 3x plus 1, the outer derivative is 2 times (3x plus 1) and the inner derivative is 3, so the answer is 6 times (3x plus 1).

## Finding a minimum

A smooth function reaches a minimum where its slope is zero. Setting the derivative to zero and solving gives candidate points. A positive second derivative there means the curve bends upward, so the point is a minimum. This is how some models, such as linear regression with squared loss, are solved in closed form.

## Partial derivatives and the gradient

Models have many parameters, so the loss is a function of many variables. A partial derivative measures the slope with respect to one variable while holding all the others fixed. For f of w1 and w2 equal to w1 squared plus 3 times w1 times w2, the partial derivative with respect to w1 is 2 times w1 plus 3 times w2, and with respect to w2 it is 3 times w1.

The gradient is the vector that collects all the partial derivatives. It points in the direction in which the function rises fastest, and its length says how steep that rise is. Gradient descent steps in the opposite direction, which is the direction in which the loss falls fastest.

## A worked example

For one training example with input x and true value y, the squared loss of the prediction w times x is y minus w times x, squared. By the chain rule its derivative with respect to w is minus 2 times x times the quantity y minus w times x. If the prediction is too low, y minus w times x is positive and the derivative is negative, so increasing w lowers the loss.
