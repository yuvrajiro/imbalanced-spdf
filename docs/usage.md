# Usage

Four notebooks against the current API, committed with their outputs so they render
exactly as they ran.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Decision boundaries
:link: usage/decision_boundary
:link-type: doc

CART, a random forest and all three shape-penalized estimators on the same spirals,
across three imbalance ratios and an identical leaf budget. The most direct way to see
what the penalty does to a decision set — and where it fails if `weight` is left behind.
:::

:::{grid-item-card} Simulation study
:link: usage/simulation_study
:link-type: doc

The same comparison scored rather than drawn: F1, balanced accuracy and G-mean on two
synthetic problems as the minority thins.
:::

:::{grid-item-card} The three estimators
:link: usage/ensembles
:link-type: doc

`SVRTree`, `SPBaDF` and `SPBoDF` end to end — the leaf-label readouts, the
vote-fraction `predict_proba`, and where `SPBoDF` departs from the other two.
:::

:::{grid-item-card} Options
:link: usage/options
:link-type: doc

What `pen`, `split_search`, `growth_policy` and `sample_weight` actually change,
including the settings where each one stops mattering.
:::

::::

```{toctree}
:hidden:

usage/decision_boundary
usage/simulation_study
usage/ensembles
usage/options
```
