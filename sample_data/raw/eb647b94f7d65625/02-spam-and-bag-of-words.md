# Turning text into numbers

A model can only work with numbers, so an email must be converted into a list of numbers before a spam filter can look at it. The conversion is called feature extraction, and the list of numbers it produces is a feature vector.

## The dictionary and the bag of words

The simplest method starts by building a dictionary: every distinct word found in the training emails is given its own position, for example "free" is position 1, "offer" is position 2, "meeting" is position 3, and so on.

To convert one email, look at each dictionary word in turn. Put a 1 at that word's position if the email contains the word, and a 0 if it does not. The result is a long vector of ones and zeros. This representation is called a bag of words, because it records which words are present and forgets everything about their order. "Free money now" and "money free now" give exactly the same vector.

## Why the vectors are mostly zeros

A real dictionary can hold tens of thousands of words, but a single email uses only a few dozen of them. Almost every entry in its vector is zero. Storing all those zeros wastes memory.

Libraries therefore use a sparse representation: they store only the positions of the non-zero entries and treat every other position as zero. The numbers describe the same email, but the memory needed drops by a large factor.

## What the bag of words cannot do

Because the order of words is thrown away, the bag of words cannot tell "the dog bit the man" from "the man bit the dog". It also treats every word as equally important. Later methods fix these weaknesses, but the bag of words remains a strong, cheap baseline for text such as spam.
