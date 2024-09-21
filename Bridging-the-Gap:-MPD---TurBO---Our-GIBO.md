# Comparing MPD, TuRBO, and GIBO

## Problem Statement

There are challenges with comparing our existing work with those of MPD:
- It has been difficult to run and replicate the results of the `mujoco`-based environments, even within the MPD repo.
- The synthetic functions mostly work, but it uses pre-generated information about priors and lengthscales which *are* incorporated into the MPD algorithm but are not for GIBO + TurBO. Configuring GIBO and TuRBO to incorporate that prior knowledge seemed out of scope.

## Proposed Solution:

Since GIBO and TuRBO already run on the same set of APIs, we want to bring MPD as close as possible to it. Fortunately, `custom_functions` in MPD are **very** similar to how GIBO and TuRBO work:
- Agnostic to priors/lengthscales
- A completely isolated module
- I _can_ replicate MPD's performance on it locally
- Uses the same API for objective function as GIBO + TuRBO.

This provides us an opportunity to compare MPD, GIBO and TuRBO directly.

## Approach

We will:
- Run GIBO, TuRBO, MPD on the `custom` function as implemented in MPD. It turns out this is just a 200D rover control problem.
- Run GIBO, TuRBO, MPD on the `Ackley` numeric function from `botorch.test_functions`, as been previously used in the GIBO vs TuRBO comparisons.

## Part 1: `custom` (200D Rover) Function

We will take the `src/custom_functions.py` file as-is from the MPD repository and use it in the TurBO/GIBO repository. This works because it's a fully self-contained module.

Due to various differences between my repository & MPD's, experiments using the `custom` functions will be ran separately. 

Then, the results will come together in it's own plot.

## Part 2: `Ackley` Function


