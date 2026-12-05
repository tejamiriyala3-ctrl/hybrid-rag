# Vectors, matrices and notation

Machine learning papers and notes are written in a compact mathematical shorthand. This page explains the symbols used elsewhere in this collection.

## Scalars, vectors and matrices

A scalar is a single number, such as 5 or 0.3. A vector is an ordered list of numbers, for example (2, 3, 7). The number of entries is the dimension of the vector, so this example has dimension 3. In machine learning the features of one example, such as the word counts of an email or the size and age of a flat, are collected into a feature vector, usually written x. The individual entries are written x1, x2, x3 and so on.

A matrix is a rectangular grid of numbers with rows and columns. A data set of m examples with n features each is stored as a matrix with m rows and n columns: every row is one example and every column is one feature.

## Adding and scaling vectors

Two vectors of the same dimension are added entry by entry: (1, 2, 3) plus (4, 5, 6) is (5, 7, 9). Multiplying a vector by a scalar multiplies every entry: 2 times (1, 2, 3) is (2, 4, 6).

## The dot product

The dot product of two vectors of the same dimension multiplies the matching entries and adds the results. For (1, 2, 3) and (4, 5, 6) it is 1 times 4, plus 2 times 5, plus 3 times 6, which is 32. The result is one number, not a vector. The dot product of a weight vector w and a feature vector x, written w times x, is the weighted sum used by linear regression, logistic regression and support vector machines.

## Length of a vector

The length of a vector, also called its Euclidean norm, is the square root of the sum of its squared entries. The vector (3, 4) has length the square root of 9 plus 16, which is 5. Longer vectors have larger norms, and the norm of the weight vector appears in the margin of a support vector machine.

## Summation and argmin

The Greek letter sigma means "add up". The sum from i equal to 1 to m of a quantity means: compute the quantity for each example from the first to the m-th and add the results.

The notation min of f(w) means the smallest value the function f can take. The notation argmin of f(w) means something different: the value of w at which f is smallest. When a learning algorithm is described as "finding the argmin of the loss", it is looking for the parameters that make the loss smallest, not for the loss value itself. Argmax is the same idea for the largest value.
