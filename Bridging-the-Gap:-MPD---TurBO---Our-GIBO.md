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

### Replicating MPD's `custom` function as-is

To run the `custom` functions in MPD, we simply need to create a light-weight python environment and follow their instructions. The existing environment from <THE OTHER ARTICLE> will work for this.

As the README states:

> Run the Rover trajectory planning function with the proposed method MPD.
>
> ```
> python run_custom_experiment.py -c ./configs/custom_experiment/mpd_default.yaml
> ```

The script itself requires some additional logic to **store** the outputs, and visualize the results. That is implemented here. Running this on `UBC Sockeye` cluster, we can find the results:

<img width="450" src="https://github.com/user-attachments/assets/d3987e4f-d9ae-46fb-ab39-79903f90238b">

This is **highly** similar to the results from the paper, screenshotted below:

<img width="420" alt="Screenshot 2024-09-21 at 3 53 04 PM" src="https://github.com/user-attachments/assets/e14cb325-0ad5-4d7b-b660-f56d6156d189">

### Getting GIBO and TuRBO working on `custom` functions

Since the `src/custom_functions.py` file is an isolated module, we can copy this file as is and use it for `TuRBO` and `GIBO`. All in all, the API was highly similar. A few minor changes were required:
- Change from negative to positive because MPD runs gradient *ascent* but TuRBO and GIBO run gradient *descent*
- Add support for both `torch.tensor` (1 x D) inputs and `numpy.array` (0 X D) inputs used by GIBO and TuRBO respectively.

Similarly, we run this on the UBC Sockeye cluster, and yield the following results:

INSERT RESULTS HERE

## Part 2: `Ackley` Function

Next, let's also investigate the opposite direction - run MPD on something which TuRBO and GIBO performs well on. Since the APIs are the same, the engineering effort required is minimal. 

### Running GIBO / TuRBO on Ackley
This is already implemented. To keep things fair *at least* at the dimension level, we will run Ackley with `D=200`. The results look something like this:

RESULTS

### Running MPD on `Ackley`

Fortunately, the engineering effort is minimal. Here are some of the additions to the `run_custom_experiment.py` file, mostly for:
- Adding additional argument to choose between `Ackley` and `Rover` functions
- Ensuring Ackley is *negated* for MPD

The results look something like this:

<img width="450" src="https://github.com/user-attachments/assets/bd97e9dc-2fe3-418f-a33e-1f1035be71e5">


## Commentary and Conclusions

Some ideas/threads to pull on:
- Why does TuRBO/GIBO perform so poorly on the `Rover` function?
- It seems like the configurations for the GP for MPD make it good at `Rover` and maybe not other things. Could we confirm this hypothesis?