# Using MPD in 2024

## Purpose
This document aims to record some of the challenges and workarounds discovered when working with the MPD code. Can serve as a good onboarding guide for some. It will be broken into sub-sections with no particular order. You can see those subsections on the right hand side table of contents.

## Environment

The first part of working with any repository is setting up it's environment. The `local-bo-mpd` repository inherits this from the [`gibo`](https://github.com/sarmueller/gibo) repository, which, most importantly, relies on `mujoco_py` which is shown as ["deprecated" on their main repository](https://github.com/openai/mujoco-py).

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

> ⚠️ The rest of this guide runs on tommysteryy/local-bo-mpd branch [`run-minimally-changed-mpd`](https://github.com/tommysteryy/local-bo-mpd/tree/run-minimally-changed-mpd)

### RL experiments

#### `mpd_default.yaml`

This is the configuration suggested to be used in the main README. 

```bash
python run_rl_experiment.py -c ./configs/rl_experiment/mpd_default.yaml
```

This will output this error after the first iteration:

```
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
Which does not hold true, I guess, for the environment it is being run on.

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

And this will allow the run to continue and at least finish the experiment. In fact, it yielded this result:

![mpd_w_turbo](https://github.com/user-attachments/assets/0900d72c-c01c-46a3-b9bc-8fbd555be5c1)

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
..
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

##### Workaround

Unfortunately, no workaround was discovered for this. My intuition says that this is a result of a mismatch between the priors set in the configuration and in the actual values.

#### Swimmer & Hopper

These are two other `mujoco`-based environments that you can run with similar commands, but unfortunately I found the same error as above.


### "Custom" Function

The custom functions can be run with:

```bash
python run_custom_experiment.py -c ./configs/custom_experiment/mpd_default.yaml
```

I would suggest increasing the `max_objective_calls` number so you get longer runs.

And it runs very well, pretty much identical performance to [those in the paper](https://arxiv.org/pdf/2210.11662).

![performance](https://github.com/user-attachments/assets/8ea90ed8-74ad-455f-a721-0f148d3af6d0)

To run this, you will need the changes [here](https://github.com/tommysteryy/local-bo-mpd/pull/4/files#diff-72315106b483fae1824d8d95146ca918c2bb3e63983516b5ae2837cbb0c4fab9R54-R99) for `run_custom_experiment.py` and create the plots in a jupyter notebook like [this one](https://github.com/tommysteryy/local-bo-mpd/blob/3a3110e458747f4c2e6fa6ed46e49d2eda7ad310/notebooks/evaluate_custom_experiment.ipynb).


### Synthetic Functions
The synthetic functions will run with a two-step process. 

```bash
# To generate data
python generate_data_synthetic_functions.py -c ./configs/synthetic_experiment/generate_data_default.yaml

# To run the algorithms
python run_synthetic_experiment.py -c ./configs/synthetic_experiment/mpd_default.yaml -cd ./configs/synthetic_experiment/generate_data_default.yaml
```

This ran without any errors, but processing the outputs are a bit difficult. You can use the [`evaluate_synthetic_experiments.ipynb` from the gibo repository](https://github.com/sarmueller/gibo/blob/467130228806206f4f354bab667ed9e0ca3473e9/notebooks/evaluation_synthetic_experiment.ipynb). Minor changes may be required.

I got results that looked like this:

![output](https://github.com/user-attachments/assets/d55ed8ca-7852-489e-bdfa-efacd918d7e4)


## Next Steps

- Change some of the configurations to try out your own experiments from their repo!

