# Bayes' rule and naive Bayes

## The rule

Bayes' rule reverses a conditional probability. It states that the probability of A given B equals the probability of B given A, times the probability of A, divided by the probability of B.

Each part has a name. The prior is P(A), what we believed before seeing the evidence. The likelihood is P(B given A), how probable the evidence is if A is true. The evidence, or marginal, is P(B), how probable the evidence is overall. The posterior is P(A given B), what we believe after seeing the evidence.

The overall probability of the evidence comes from the law of total probability: add up the probability of the evidence under each possible case, weighted by how likely each case is.

## A spam example with numbers

Suppose 20 percent of all emails are spam. The word "free" appears in 50 percent of spam emails and in 5 percent of ordinary emails. What is the probability that an email is spam when it contains "free"?

First find how often "free" appears overall: 0.5 times 0.2 from spam, plus 0.05 times 0.8 from ordinary mail, gives 0.14. Then apply the rule: 0.5 times 0.2, divided by 0.14, is about 0.71. Seeing the word raises the probability of spam from the prior of 0.20 to a posterior of about 0.71.

## The base rate matters

A medical test example shows why the prior cannot be ignored. Suppose 1 percent of people have a disease, the test finds 90 percent of sick people, and it wrongly flags 9 percent of healthy people. Of 1000 people, 10 are sick and 9 of them test positive, while 99 of the 990 healthy people also test positive. A person with a positive test has only 9 out of 108 chances of being sick, about 8 percent. Forgetting the low base rate leads people to expect a much higher figure.

## Naive Bayes

The naive Bayes classifier uses Bayes' rule to classify, for example, an email as spam or not. For each class it multiplies the prior of the class by the probability of each word given the class, and it picks the class with the larger result. It is called naive because it assumes the words are independent of each other once the class is known. That is rarely true, yet the method often works well, trains in one pass over the data and is very fast. In practice the probabilities are added as logarithms, because multiplying many small numbers underflows to zero.
