# Overfitting and how to prevent it

## What overfitting is

A model overfits when it learns the quirks and noise of its training examples instead of the pattern behind them. It then looks excellent on the training data and does badly on new data. The two errors move apart: the training error keeps falling, while the error on held-out data stops falling and starts to rise.

## Why it happens

Overfitting happens when a model is too flexible for the amount of data it has. A model with many parameters and only a few examples has enough freedom to pass through every training point, noise included. A straight line cannot overfit a curved pattern, but a polynomial of high degree can pass exactly through every point and still predict wildly between them.

Noise makes it worse. Real measurements always contain random errors. A flexible model cannot tell the error from the signal, so it memorises both.

## Spotting it

Compare the error on the training set with the error on a validation set that the model has never trained on. A large and growing gap is the sign of overfitting. The opposite problem, underfitting, shows up as a high error on both sets: the model is too simple to capture the pattern.

## Preventing it

- Use more training data. With more examples, random noise averages out and the true pattern stands out.
- Use a simpler model, for example a lower polynomial degree, fewer features or a smaller network.
- Add regularisation. A penalty on large weights discourages the model from bending to fit noise. L2 regularisation adds the squared weights to the loss, and L1 regularisation adds their absolute values and tends to set some weights to exactly zero.
- Stop training early. Watch the validation error and stop when it no longer improves.
- Use cross-validation to choose the model's settings. The data is split into several parts, and each part takes a turn as the held-out set.

No single remedy always works. The usual practice is to measure the gap on held-out data, then try the cheapest remedy first.
