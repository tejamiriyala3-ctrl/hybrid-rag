# Support vector machines

A support vector machine, or SVM, is a classifier that separates two groups of examples with a straight boundary. In two dimensions the boundary is a line, in three it is a flat plane, and in more dimensions it is called a hyperplane.

## The decision rule

The boundary is described by a weight vector w and a bias b. For a new example x, the machine computes the score w times x minus b. The sign function then turns the score into a label: it returns plus one for a positive score and minus one for a negative score. The two labels stand for the two classes, for example spam and not spam.

## The margin

Many different lines can separate the same two groups. The SVM picks the one with the widest margin, which is the empty street between the groups. The examples that sit on the edge of the street are called the support vectors, because they alone decide where the boundary goes.

The width of the margin depends on the length of the weight vector, written as the Euclidean norm of w. A smaller norm gives a wider margin, and a larger norm gives a narrower one. To obtain the widest possible street, the SVM therefore minimises the norm of w, subject to every training example being on the correct side.

## When a straight line is not enough

Sometimes no straight boundary can separate the classes. The SVM then uses a kernel. A kernel does not literally draw a curve. It is a mathematical shortcut that behaves as if the data had been moved into a space with many more dimensions, where a straight separator does become possible. Seen back in the original space, the boundary looks curved.

## Soft margins

Real data is noisy, and a perfect separation may not exist. A soft-margin SVM allows a few examples to be on the wrong side or inside the street, and charges a penalty for each. A setting called C controls the trade-off: a large C punishes mistakes heavily and gives a narrow margin, a small C tolerates mistakes and gives a wider margin.
