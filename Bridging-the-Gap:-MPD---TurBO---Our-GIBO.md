# Comparing results across

There are challenges with comparing our existing work with those of MPD:
- It has been difficult to run and replicate the results of the `mujoco`-based environments, even within the MPD repo.
- The synthetic functions mostly work, but it uses pre-generated information about priors and lengthscales which *are* incorporated into the MPD algorithm but are not for GIBO + TurBO

However, there is a glimmer of hope. The `custom` functions created by MPD are a great candidate. It is:
- Agnostic to priors/lengthscales
- A completely isolated module
- I _can_ replicate MPD's performance on it locally
- Fits with the API of GIBO + TuRBO as they currently work.

Hence, if we can run _both_ algorithms on this, we have an opportunity to compare them.

# Approach

We will take the `src/custom_functions.py` file as-is from the MPD repository and use it in the TurBO/GIBO repository. This works because it's a fully self-contained module.

Due to various differences between my repository & MPD's, experiments using the `custom` functions will be ran separately. 

Then, the results will come together in it's own plot.


