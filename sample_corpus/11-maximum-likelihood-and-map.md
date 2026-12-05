# Maximum likelihood and MAP estimation

## Likelihood

The likelihood of a parameter is the probability that the model, with that parameter, would produce the data we actually observed. We treat the data as fixed and the parameter as the unknown, and ask which parameter value makes the data most probable.

## Maximum likelihood on a coin

A coin is flipped 10 times and shows heads 7 times. Let p be the probability of heads. The probability of exactly this sequence is p to the power 7 times 1 minus p to the power 3, and this is the likelihood of p. Multiplying many probabilities gets awkward, so we maximise its logarithm instead, which turns the product into a sum and has its peak at the same place. Setting the derivative of the log-likelihood to zero gives p equal to 7 over 10. The maximum likelihood estimate is simply the observed fraction of heads.

This is the principle behind many training objectives. Logistic regression chooses the weights that maximise the log-likelihood of the observed labels, and minimising the negative log-likelihood, which is the cross-entropy loss, gives exactly the same weights.

## The weakness of maximum likelihood

With little data, maximum likelihood can be extreme. If a coin is flipped twice and lands heads both times, the estimate is p equal to 1, which says tails is impossible. We would not believe that, because we have prior knowledge that coins are usually close to fair.

## Maximum a posteriori estimation

MAP estimation adds that prior knowledge. By Bayes' rule the posterior of the parameter is proportional to the likelihood times the prior, and MAP picks the parameter that maximises this product. For the coin, a prior that favours fair coins acts like extra imaginary flips. A prior worth 5 imaginary heads and 5 imaginary tails turns the estimate for 7 heads in 10 flips into 11 over 18, about 0.61, pulled from 0.7 towards 0.5. With the extreme two-flip data the estimate stays reasonable instead of jumping to 1.

## Links to regularisation

MAP explains regularisation. A prior that expects weights to be small and bell-shaped, a Gaussian prior, adds the squared size of the weights to the loss, which is L2 regularisation. A prior with a sharper peak at zero, a Laplace prior, adds the absolute size of the weights, which is L1 regularisation. As the amount of data grows, the likelihood outweighs the prior and the MAP estimate approaches the maximum likelihood estimate.
