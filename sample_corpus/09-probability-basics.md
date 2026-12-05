# Probability, sets, union and intersection

## Experiments and events

A random experiment has an outcome that cannot be predicted exactly, such as rolling a die. The sample space is the set of all possible outcomes. For one roll of a fair six-sided die it is {1, 2, 3, 4, 5, 6}. An event is any set of outcomes we care about. The probability of an event is a number between 0 and 1: 0 means impossible, 1 means certain, and the probabilities of all the individual outcomes add up to 1. With a fair die every outcome has probability 1 over 6.

## Union and intersection with an example

Because events are sets, set operations describe combinations of events. Take two events on one die roll: A is "the roll is even", so A is {2, 4, 6}, and B is "the roll is greater than 3", so B is {4, 5, 6}.

The union of A and B, written A union B, is the set of outcomes that are in A, or in B, or in both. Here it is {2, 4, 5, 6}, so the probability that the roll is even or greater than 3 is 4 over 6.

The intersection of A and B, written A intersect B, is the set of outcomes that are in both A and B. Here it is {4, 6}, so the probability that the roll is even and greater than 3 is 2 over 6.

The complement of A is the set of outcomes not in A. For "even" it is {1, 3, 5}, and the probability of the complement is 1 minus the probability of A.

## The addition rule

Counting the outcomes in both events twice would overcount, so the probability of a union is P(A) plus P(B) minus P(A and B). For the die: 3 over 6 plus 3 over 6 minus 2 over 6 gives 4 over 6, which matches the direct count. If two events cannot happen together, they are mutually exclusive, their intersection is empty, and the probability of the union is simply the sum.

A second example with emails: suppose that out of 100 emails, 30 contain the word "free", 20 are spam, and 15 are both. The number that contain "free" or are spam is 30 plus 20 minus 15, which is 35, a probability of 0.35. The number that contain "free" and are spam is 15, a probability of 0.15.

## Conditional probability and independence

The conditional probability of A given B is the probability of A when we know B happened: P(A given B) equals P(A and B) divided by P(B). In the email example, the probability that an email is spam given that it contains "free" is 15 over 30, which is 0.5.

Two events are independent if knowing one tells you nothing about the other, which means P(A and B) equals P(A) times P(B). Two coin flips are independent. The words in an email usually are not, which is why methods that assume independence are simple but approximate.
