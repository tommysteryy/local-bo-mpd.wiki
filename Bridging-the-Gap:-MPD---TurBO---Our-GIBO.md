# Comparing MPD, TuRBO, and GIBO

## Problem Statement

There are challenges with comparing our existing work with those of MPD:
- It has been difficult to run and replicate the results of the `mujoco`-based environments, even within the MPD repo.
- The synthetic functions mostly work, but it uses pre-generated information about priors and lengthscales which *are* incorporated into the MPD algorithm but are not for GIBO + TurBO. 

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

Note: Due to time constraints, I was unable to unify the two frameworks, so instead I ran them each in their own space. This also helped prevent any unwanted performance changes. The GIBO and TuRBO experiments were, as usual, run in [`tommysteryy/local-bo`](https://github.com/tommysteryy/local-bo); while the MPD experiments were run in [`tommysteryy/local-bo-mpd`](https://github.com/tommysteryy/local-bo-mpd).

## Part 1: `custom` (200D Rover) Function

### Replicating MPD's `custom` function as-is

To run the `custom` functions in MPD, we simply need to create a light-weight python environment and follow their instructions. The existing environment from <THE OTHER ARTICLE> will work for this.

As the README states:

> Run the Rover trajectory planning function with the proposed method MPD.
>
> ```
> python run_custom_experiment.py -c ./configs/custom_experiment/mpd_default.yaml
> ```

The script itself requires some additional logic to **store** the outputs, and visualize the results. That is implemented [here](https://github.com/tommysteryy/local-bo-mpd/pull/4/files#diff-72315106b483fae1824d8d95146ca918c2bb3e63983516b5ae2837cbb0c4fab9). Running this on `UBC Sockeye` cluster, we see the following results:

<img width="450" src="https://github.com/user-attachments/assets/d3987e4f-d9ae-46fb-ab39-79903f90238b">

This is **highly** similar to the results from [the paper](https://arxiv.org/pdf/2210.11662), screenshotted below:

<img width="420" alt="Screenshot 2024-09-21 at 3 53 04 PM" src="https://github.com/user-attachments/assets/e14cb325-0ad5-4d7b-b660-f56d6156d189">

### Running GIBO and TuRBO on `custom` functions

Since the `src/custom_functions.py` file is an isolated module, we can copy this file as is and use it for `TuRBO` and `GIBO`. All in all, the API was highly similar. A [few minor changes](https://github.com/tommysteryy/local-bo/pull/71/files#diff-548ab2bb7656d162ffb77e4ee2e6ea61dc194bd1483bfbe0552ce02bac05e042) were required:
- Change from negative to positive because MPD runs gradient maximization but TuRBO and GIBO run minimization
- Add support for both `torch.tensor` (1 x D) inputs and `numpy.array` (0 X D) inputs used by GIBO and TuRBO respectively.

Finally, to run this test you need to run:

```bash
python experiment.py \
        --objective=custom_function_mpd \
        --dim=200 \
        --gibo_method=global \
        --iters=750 \
        --max_samples_per_iteration=10 \
        --delta=0.8 \
        --chase_min=False \
        --save_data=True \
        --delay_optimize_hypers=False
```

Similarly, we run this on the UBC Sockeye cluster, and yield the following results:

<img width="450" alt="Screenshot 2024-09-21 at 3 53 04 PM" src="https://github.com/user-attachments/assets/cb00616a-9615-4e04-bc38-7a519f87ae5c">

### Commentary
- MPD out-performs both GIBO and TuRBO significantly on this problem
- From my limited testing, it seems like when GIBO runs well, TuRBO doesn't; and vice versa. Perhaps something about their initialization points favouring certain types of algorithms. 
- GIBO across multiple runs gets "stuck" around the 400 mark

## Part 2: `Ackley` Function

Next, let's also investigate the opposite direction - run MPD on something which TuRBO and GIBO performs well on. Since the APIs are the same, the engineering effort required is minimal. 

### Running GIBO / TuRBO on Ackley
This is already implemented. To keep things fair *at least* at the dimension level, we will run Ackley with `D=200`. 

This can be produced with:

```bash
# Be in local-bo repo root, with pyenv activated
python experiment.py \
        --objective=ackley \
        --dim=200 \
        --gibo_method=global \
        --iters=750 \
        --max_samples_per_iteration=10 \
        --delta=0.8 \
        --chase_min=False \
        --save_data=True \
        --delay_optimize_hypers=False
```

The results look something like this:

<img width="600" src="https://github.com/tommysteryy/local-bo/blob/add-custom-function-mpd/plots/experiments/turbo_vs_gibo/turbo_vs_gibo_092224_003651.png?raw=true">

### Running MPD on `Ackley`

Fortunately, the engineering effort is minimal. Here are some of the additions to the `run_custom_experiment.py` file, mostly for:
- Adding additional argument to choose between `Ackley` and `Rover` functions
- Ensuring Ackley is *negated* for MPD

We implemented these changes here, and this is the command to run MPD on the `Ackley` function:

```bash
python run_custom_experiment.py -c ./configs/turbo_experiment/09242024/mpd_default.yaml -o ackley
```

The results look something like this:

<img width="450" src="https://raw.githubusercontent.com/tommysteryy/local-bo-mpd/refs/heads/1-run-all-rl-experiments/experiments/turbo_experiment/09212024/mpd/mpd-on-ackley-200.png">
<img width="450" src="https://github.com/tommysteryy/local-bo-mpd/blob/1-run-all-rl-experiments/experiments/turbo_experiment/09222024/mpd/mpd.png">

To see which configurations each plot came from, please check the markdown for this file and you can find the image link which points to a experiment folder in the `tommysteryy/local-bo-mpd` repository.

### Commentary

- On the same number of iterations, GIBO outperforms MPD on this problem. MPD outperforms TuRBO though, which is interesting given that the [TuRBO paper](https://arxiv.org/pdf/1910.01739) also uses this function as one of its benchmarks.
- Somehow across many runs, the starting point for GIBO/TuRBO is almost always around ~14 and MPD is commonly around ~7. Maybe the way I configured it was incorrect.

## Commentary and Conclusions

Some ideas/threads to pull on:
- We can expand this approach to continue to compare MPD with TuRBO/GIBO. The [official TuRBO repo](https://github.com/uber-research/TuRBO) links many RL-based functions that use this same API, and can be ran on MPD. That would provide even more comparisons across the algorithms.
  - The mistake I made was trying to *move* MPD into our existing framework, which introduces a lot of margin for error.