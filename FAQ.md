# Frequently Asked Questions about zfit in usage

## General

### There are many warnings and prints

Most of them are from TensorFlow and are purely informational nature. You can make zfit suppress them by setting the environment variable 'ZFIT_DISABLE_TF_WARNINGS' to a true value (1, ...).

## Fitting and minimization

### My fit does not converge

There can be several reasons causing this issue. First thing to try is to set the verbosity of the minimizer high, e.g. to 10 (this can be done when creating the minimizer).

The output is the parameter values, loss and gradients as used by the minimizer.

#### initial values

*very likely*

Most algorithms (Minuit,...) are _local_ optimizers. They search in the vicinity of their starting values for the minimum. It can be crucial to be not too far from the actual minimum. If in doubt, try to start very close and see if the fit converges. Then start moving away.

#### step size

*likely, mostly with yields involved*

Parameters have a step size. This is crucial for the minimization to be in the correct order of magnitude and defaults to something around 1e-4. Mostly for yields, this value has to be adjusted (increased).

#### gradient

*unlikely, except if arbitrary Python code*

TensorFlow, the underlying engine, provides automatic (~analytic) gradients. But for several reasons (e.g. if you use a `z.py_function`, or a non-gradient supported function (unlikely) etc.) can lead to a wrong gradient computation.
Using numerical derivatives can solve this problem.
`zfit.settings.options['numerical_grad'] = True`