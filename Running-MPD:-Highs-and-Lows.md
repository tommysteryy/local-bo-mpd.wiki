# Using MPD in 2024

## Purpose
This document aims to record some of the challenges and workarounds discovered when working with the MPD code. Can serve as a good onboarding guide for some. It will be broken into sub-sections with no particular order. You can see those subsections on the right hand side table of contents.

## Environment

The first part of working with any repository is setting up it's environment. The `local-bo-mpd` repository inherits this from the `gibo` repository, which, most importantly, relies on `mujoco_py` which is shown as ["deprecated" on their main repository](https://github.com/openai/mujoco-py).

I found it quite difficult to work with `mujoco_py` but if you're up for it, [this](https://pytorch.org/rl/main/reference/generated/knowledge_base/MUJOCO_INSTALLATION.html#common-issues-during-import-or-when-rendering-mujoco-environments) is a good resource.

After many tries, I could not seem to get `mujoco_py` work to compile within MPD due to the environment. Hence, I chose to upgrade to the new python bindings. This is also the suggestion from the `mujoco_py` repository.

### Using new `mujoco` bindings

#### Set up

Follow the [initial instructions from here](https://www.danaukes.com/notebook/mujoco-notes/) to install some of the binaries needed _but not packaged with_ `mujoco`.

```bash
#conda create --name mujoco_env
conda create -n mujoco python=3.9
conda activate mujoco
conda install pip
# cannot install jupyter, but you can install jupyter lab, according to this: <https://stackoverflow.com/questions/50675004/conflicting-python-version-in-jupyter-notebookconda>
conda install jupyterlab scipy
conda install -c conda-forge glew
conda install -c conda-forge mesalib
conda install -c anaconda mesa-libgl-cos6-x86_64
conda install -c menpo glfw3
pip install mujoco==2.3.7 mediapy mujoco-python-viewer
```

Then, install our environment's specific things:
```
pip install botorch gpytorch torch torchvision gymnasium imageio
```
From my testing, it didn't seem like we needed to pin these libraries. Often, _pinning_ was what created a ton of errors.

#### Updating code for new bindings
There were small minor changes necessary for running `mujoco` based environments with the new bindings. These were mostly because of upgrades of the `gymnasium` package.

Those changes are summarized [here](https://github.com/tommysteryy/local-bo-mpd/pull/3/files).


## Re-running Experiments on main README

The README lists 3 different experiments you can run with a simple command. Here are my results with each and some potential workarounds.

### RL experiments

#### `mpd_default.yaml`

This is the configuration suggested to be used in the main README. 
```bash
python run_rl_experiment.py -c ./configs/rl_experiment/mpd_default.yaml
```

This will output this error after the first iteration:

```
Uphill prob: 1.0
Uphill prob: 1.0
Done acquiring points for gradient
theta_t: [[ 3.78570367e-05 -1.96480583e-02  5.76127060e-02  2.29493920e-02
   4.98889834e-02 -3.79830152e-02  1.32965315e-02  1.07433265e-02
   7.60626644e-02  3.39697511e-03  1.52001921e-02  5.36500067e-02
   3.11963744e-02  6.52932227e-02 -4.41884957e-02 -3.13120382e-03]] predicted mean  7.98 and variance  0.52 of f(theta_i).
lengthscale: [[0.15499999 0.15499999 0.15499999 0.15499999 0.15499999 0.15499999
  0.15499999 0.15499999 0.15499999 0.15499999 0.15499999 0.15499999
  0.15499999 0.15499999 0.15499999 0.15499999]], outputscale: 1.708846926689148,  noise [0.01]
--- Iteration 2 (17 objective calls so far) ---
Start of step.
Reward of parameters theta_(t-1): 0.07.
Traceback (most recent call last):
  File "/arc/project/st-gpleiss-1/txu25/local-bo-mpd/run_rl_experiment.py", line 94, in <module>
    params, calls_in_iteration = loop(
  File "/arc/project/st-gpleiss-1/txu25/local-bo-mpd/src/loop.py", line 79, in loop
    optimizer()
  File "/arc/project/st-gpleiss-1/txu25/local-bo-mpd/src/optimizers.py", line 49, in __call__
    self.step()
  File "/arc/project/st-gpleiss-1/txu25/local-bo-mpd/src/optimizers.py", line 1068, in step
    botorch.fit.fit_gpytorch_model(mll)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 164, in fit_gpytorch_model
    mll = fit_gpytorch_mll(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 105, in fit_gpytorch_mll
    return FitGPyTorchMLL(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/utils/dispatcher.py", line 93, in __call__
    return func(*args, **kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 252, in _fit_fallback
    optimizer(mll, closure=closure, **optimizer_kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/fit.py", line 92, in fit_gpytorch_mll_scipy
    result = scipy_minimize(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/core.py", line 109, in scipy_minimize
    raw = minimize_with_timeout(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/utils/timeout.py", line 80, in minimize_with_timeout
    return optimize.minimize(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_minimize.py", line 713, in minimize
    res = _minimize_lbfgsb(fun, x0, args, jac, bounds,
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_lbfgsb_py.py", line 369, in _minimize_lbfgsb
    f, g = func_and_grad(x)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 296, in fun_and_grad
    self._update_fun()
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 262, in _update_fun
    self._update_fun_impl()
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 163, in update_fun
    self.f = fun_wrapped(self.x)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 145, in fun_wrapped
    fx = fun(np.copy(x), *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_optimize.py", line 78, in __call__
    self._compute_if_needed(x, *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_optimize.py", line 72, in _compute_if_needed
    fg = self.fun(x, *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/core.py", line 150, in __call__
    value_tensor, grad_tensors = self.closure(**kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/core.py", line 64, in __call__
    values = self.forward(**kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/model_closures.py", line 176, in closure
    log_likelihood = mll(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/module.py", line 31, in __call__
    outputs = self.forward(*inputs, **kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/mlls/exact_marginal_log_likelihood.py", line 65, in forward
    res = self._add_other_terms(res, params)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/mlls/exact_marginal_log_likelihood.py", line 44, in _add_other_terms
    prior_term = prior.log_prob(closure(module))
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/priors/prior.py", line 27, in log_prob
    return super(Prior, self).log_prob(self.transform(x))
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/torch/distributions/uniform.py", line 84, in log_prob
    self._validate_sample(value)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/torch/distributions/distribution.py", line 315, in _validate_sample
    raise ValueError(
ValueError: Expected value argument (Tensor of shape (1, 16)) to be within the support (Interval(lower_bound=0.009999999776482582, upper_bound=0.30000001192092896)) of the distribution UniformPrior(low: 0.009999999776482582, high: 0.30000001192092896), but found invalid values:
tensor([[0.1527, 0.1387, 0.0492, 0.1368, 0.0865, 0.1096, 0.1523, 0.1315, 0.0048,
         0.1456, 0.1393, 0.0813, 0.1277, 0.0309, 0.0854, 0.1571]],
       grad_fn=<SoftplusBackward0>)
```

The root of the issue lies here, in the `./configs/rl_experiment/mpd_default`:
```yaml
lengthscale_hyperprior:
    prior: uniform
    kwargs:
        a: 0.01
        b: 0.3
```
Which does not hold true, I guess, for the `swimmer` environment.

##### Workaround
To test out functionality though, we can switch out the hyperparameter configs for those used in [TurBO](https://github.com/uber-research/TuRBO/blob/de0db39f481d9505bb3610b7b7aa0ebf7702e4a5/turbo/gp.py#L47-L53):

```diff
diff --git a/configs/rl_experiment/mpd_default.yaml b/configs/rl_experiment/mpd_default.yaml
index 62a53ac..886d6bf 100644
--- a/configs/rl_experiment/mpd_default.yaml
+++ b/configs/rl_experiment/mpd_default.yaml
@@ -29,25 +29,26 @@ optimizer_config:
         ard_num_dims: dim_search_space  # If not None, each input dimension gets its own separate lengthscale.
         N_max: 32
         lengthscale_constraint:
-            constraint:
+            constraint: interval
             kwargs:
+                lower_bound: 0.005
+                upper_bound: 2.0
         lengthscale_hyperprior:
-            prior: uniform
+            prior:
             kwargs:
-                a: 0.01
-                b: 0.3
         outputscale_constraint:
-            constraint: greather_than
+            constraint: interval
             kwargs:
-                lower_bound: 0.001
+                lower_bound: 0.05
+                upper_bound: 20.0
         outputscale_hyperprior:
-            prior: normal
+            prior:
             kwargs:
-                loc: 2.
-                scale: 1.
         noise_constraint:
-            constraint:
+            constraint: interval
             kwargs:
+                lower_bound: 0.0005
+                upper_bound: 0.2
         noise_hyperprior:
             prior:
             kwargs:
```

And this produces a beautiful long running output. :))

#### `Hopper`

This can be performed using these commands:

```bash
python run_rl_experiment.py -c ./configs/rl_experiment/hopper/mpd.yaml 
```

This is the output:

```
--- Iteration 1 (0 objective calls so far) ---
Start of step.
Reward of parameters theta_(t-1): -0.00.
Acquiring points for gradient
/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/optimize.py:367: RuntimeWarning: Optimization failed in `gen_candidates_scipy` with the following warning(s):
[OptimizationWarning('Optimization failed within `scipy.optimize.minimize` with status 2 and message ABNORMAL_TERMINATION_IN_LNSRCH.')]
Trying again with a new set of initial conditions.
  warnings.warn(first_warn_msg, RuntimeWarning)
/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/optimize.py:367: RuntimeWarning: Optimization failed in `gen_candidates_scipy` with the following warning(s):
[OptimizationWarning('Optimization failed within `scipy.optimize.minimize` with status 2 and message ABNORMAL_TERMINATION_IN_LNSRCH.')]
Trying again with a new set of initial conditions.
  warnings.warn(first_warn_msg, RuntimeWarning)
/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/optimize.py:367: RuntimeWarning: Optimization failed in `gen_candidates_scipy` with the following warning(s):
[OptimizationWarning('Optimization failed within `scipy.optimize.minimize` with status 2 and message ABNORMAL_TERMINATION_IN_LNSRCH.')]
Trying again with a new set of initial conditions.
  warnings.warn(first_warn_msg, RuntimeWarning)

Moving in direction with uphill probability:  tensor([[0.8972]])
Moving in direction with uphill probability:  tensor([[0.7713]])
Moving in direction with uphill probability:  tensor([[0.8972]])
Moving in direction with uphill probability:  tensor([[0.7713]])
...
...
Moving in direction with uphill probability:  tensor([[0.8972]])
Moving in direction with uphill probability:  tensor([[0.7713]])
Moving in direction with uphill probability:  tensor([[0.8972]])
Moving in direction with uphill probability:  tensor([[0.7713]])
theta_t: [[-0.17362507  0.5112879  -1.4851066   0.84561396 -0.7275307   0.9477434
   0.14092803 -1.239578    0.6079585   0.12926438 -0.24365216  0.31042287
   0.4336487   0.32059255 -0.03370907  0.14188176 -0.16968247 -0.01220222
   0.25563812  0.10253462 -0.20760165 -0.06723877  0.01259375  0.05182513
  -0.07115347  0.00879883  0.03662021 -0.0481879  -0.04258557  0.09581632
  -0.04049188 -0.00377081  0.0717115   0.23492257 -0.6954854   1.9795604 ]] predicted mean  7.54 and variance  0.51 of f(theta_i).
lengthscale: [[0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255
  0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255
  0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255 0.255]], outputscale: 1.7129007577896118,  noise [0.02]
--- Iteration 2 (33 objective calls so far) ---
Start of step.
Reward of parameters theta_(t-1): 0.09.
Traceback (most recent call last):
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/run_rl_experiment.py", line 94, in <module>
    params, calls_in_iteration = loop(
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/src/loop.py", line 79, in loop
    optimizer()
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/src/optimizers.py", line 49, in __call__
    self.step()
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/src/optimizers.py", line 1069, in step
    botorch.fit.fit_gpytorch_model(mll)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 164, in fit_gpytorch_model
    mll = fit_gpytorch_mll(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 105, in fit_gpytorch_mll
    return FitGPyTorchMLL(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/utils/dispatcher.py", line 93, in __call__
    return func(*args, **kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 252, in _fit_fallback
    optimizer(mll, closure=closure, **optimizer_kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/fit.py", line 92, in fit_gpytorch_mll_scipy
    result = scipy_minimize(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/core.py", line 109, in scipy_minimize
    raw = minimize_with_timeout(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/utils/timeout.py", line 80, in minimize_with_timeout
    return optimize.minimize(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_minimize.py", line 713, in minimize
    res = _minimize_lbfgsb(fun, x0, args, jac, bounds,
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_lbfgsb_py.py", line 369, in _minimize_lbfgsb
    f, g = func_and_grad(x)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 296, in fun_and_grad
    self._update_fun()
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 262, in _update_fun
    self._update_fun_impl()
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 163, in update_fun
    self.f = fun_wrapped(self.x)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 145, in fun_wrapped
    fx = fun(np.copy(x), *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_optimize.py", line 78, in __call__
    self._compute_if_needed(x, *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_optimize.py", line 72, in _compute_if_needed
    fg = self.fun(x, *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/core.py", line 150, in __call__
    value_tensor, grad_tensors = self.closure(**kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/core.py", line 64, in __call__
    values = self.forward(**kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/model_closures.py", line 176, in closure
    log_likelihood = mll(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/module.py", line 31, in __call__
    outputs = self.forward(*inputs, **kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/mlls/exact_marginal_log_likelihood.py", line 65, in forward
    res = self._add_other_terms(res, params)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/mlls/exact_marginal_log_likelihood.py", line 44, in _add_other_terms
    prior_term = prior.log_prob(closure(module))
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/priors/prior.py", line 27, in log_prob
    return super(Prior, self).log_prob(self.transform(x))
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/torch/distributions/uniform.py", line 84, in log_prob
    self._validate_sample(value)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/torch/distributions/distribution.py", line 315, in _validate_sample
    raise ValueError(
ValueError: Expected value argument (Tensor of shape (1, 36)) to be within the support (Interval(lower_bound=0.009999999776482582, upper_bound=0.5)) of the distribution UniformPrior(low: 0.009999999776482582, high: 0.5), but found invalid values:
tensor([[0.3336, 0.3883, 0.0619, 0.1138, 0.2352, 0.1442, 0.3859, 0.1462, 0.1949,
         0.4638, 0.1999, 0.0474, 0.1504, 0.1503, 0.3351, 0.1541, 0.1056, 0.3605,
         0.1982, 0.4135, 0.1128, 0.3551, 0.5229, 0.3601, 0.1782, 0.3342, 0.2381,
         0.2038, 0.3022, 0.0768, 0.2493, 0.4964, 0.2898, 0.3869, 0.1146, 0.0767]],
       grad_fn=<SoftplusBackward0>)
```

There are a few issues here, it seems:
- `scipy` failing to optimize the generate_candidates in the `optimize_acqf()` function
- The probabilities being outputted being fixed, alternating numbers, indicating some kind of error
- After one MPD iteration it seems to step "out" of the UniformPrior set on the parameters.

#### Swimmer
The same error occurs for `Hopper` as it does for Swimmer:

```
...
...
Moving in direction with uphill probability:  tensor([[0.8772]])
Moving in direction with uphill probability:  tensor([[0.9883]])
Moving in direction with uphill probability:  tensor([[0.8772]])
Moving in direction with uphill probability:  tensor([[0.9883]])
Moving in direction with uphill probability:  tensor([[0.8772]])
theta_t: [[ 3.78570367e-05 -1.96480583e-02  5.76127060e-02  2.29493920e-02
   4.98889834e-02 -3.79830152e-02  1.32965315e-02  1.07433265e-02
   7.60626644e-02  3.39697511e-03  1.52001921e-02  5.36500067e-02
   3.11963744e-02  6.52932227e-02 -4.41884957e-02 -3.13120382e-03]] predicted mean  7.98 and variance  0.52 of f(theta_i).
lengthscale: [[0.15499999 0.15499999 0.15499999 0.15499999 0.15499999 0.15499999
  0.15499999 0.15499999 0.15499999 0.15499999 0.15499999 0.15499999
  0.15499999 0.15499999 0.15499999 0.15499999]], outputscale: 1.708846926689148,  noise [0.01]
--- Iteration 2 (17 objective calls so far) ---
Start of step.
Reward of parameters theta_(t-1): 0.07.
Traceback (most recent call last):
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/run_rl_experiment.py", line 94, in <module>
    params, calls_in_iteration = loop(
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/src/loop.py", line 79, in loop
    optimizer()
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/src/optimizers.py", line 49, in __call__
    self.step()
  File "/scratch/st-gpleiss-1/txu25/local-bo-mpd/src/optimizers.py", line 1069, in step
    botorch.fit.fit_gpytorch_model(mll)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 164, in fit_gpytorch_model
    mll = fit_gpytorch_mll(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 105, in fit_gpytorch_mll
    return FitGPyTorchMLL(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/utils/dispatcher.py", line 93, in __call__
    return func(*args, **kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/fit.py", line 252, in _fit_fallback
    optimizer(mll, closure=closure, **optimizer_kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/fit.py", line 92, in fit_gpytorch_mll_scipy
    result = scipy_minimize(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/core.py", line 109, in scipy_minimize
    raw = minimize_with_timeout(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/utils/timeout.py", line 80, in minimize_with_timeout
    return optimize.minimize(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_minimize.py", line 713, in minimize
    res = _minimize_lbfgsb(fun, x0, args, jac, bounds,
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_lbfgsb_py.py", line 369, in _minimize_lbfgsb
    f, g = func_and_grad(x)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 296, in fun_and_grad
    self._update_fun()
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 262, in _update_fun
    self._update_fun_impl()
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 163, in update_fun
    self.f = fun_wrapped(self.x)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_differentiable_functions.py", line 145, in fun_wrapped
    fx = fun(np.copy(x), *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_optimize.py", line 78, in __call__
    self._compute_if_needed(x, *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/scipy/optimize/_optimize.py", line 72, in _compute_if_needed
    fg = self.fun(x, *args)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/core.py", line 150, in __call__
    value_tensor, grad_tensors = self.closure(**kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/core.py", line 64, in __call__
    values = self.forward(**kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/botorch/optim/closures/model_closures.py", line 176, in closure
    log_likelihood = mll(
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/module.py", line 31, in __call__
    outputs = self.forward(*inputs, **kwargs)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/mlls/exact_marginal_log_likelihood.py", line 65, in forward
    res = self._add_other_terms(res, params)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/mlls/exact_marginal_log_likelihood.py", line 44, in _add_other_terms
    prior_term = prior.log_prob(closure(module))
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/gpytorch/priors/prior.py", line 27, in log_prob
    return super(Prior, self).log_prob(self.transform(x))
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/torch/distributions/uniform.py", line 84, in log_prob
    self._validate_sample(value)
  File "/home/txu25/.conda/envs/mujoco/lib/python3.9/site-packages/torch/distributions/distribution.py", line 315, in _validate_sample
    raise ValueError(
ValueError: Expected value argument (Tensor of shape (1, 16)) to be within the support (Interval(lower_bound=0.009999999776482582, upper_bound=0.30000001192092896)) of the distribution UniformPrior(low: 0.009999999776482582, high: 0.30000001192092896), but found invalid values:
tensor([[0.1527, 0.1387, 0.0492, 0.1368, 0.0865, 0.1096, 0.1523, 0.1315, 0.0048,
         0.1456, 0.1393, 0.0813, 0.1277, 0.0309, 0.0854, 0.1571]],
       grad_fn=<SoftplusBackward0>)
```

#### Cartpole

The same error as both `Swimmer` and `Hopper`.

## Results for RL Experiments (that ran)

### `mpd_default` with TurBO hypers:

![mpd_w_turbo](https://github.com/user-attachments/assets/0900d72c-c01c-46a3-b9bc-8fbd555be5c1)


## Results for "Custom" Experiments:
![performance](https://github.com/user-attachments/assets/8ea90ed8-74ad-455f-a721-0f148d3af6d0)

This is the first experiment which can essentially reproduce the results from the paper, pasted below for reference:


<img width="500" alt="Screenshot 2024-09-15 at 4 09 18 PM" src="https://github.com/user-attachments/assets/d0d19765-af55-4c5c-8be4-b6e072f00fcd">


