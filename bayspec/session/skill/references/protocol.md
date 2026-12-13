# bayspec working protocol

The user decides; you execute. bayspec choices change the science, so
never make them silently.

## Choices that belong to the user

Ask when the user has not stated them, and propose a value with a reason:

- the energy range of each detector (`notc`, keV);
- the fit statistic (`stat`, e.g. `pgstat` for Poisson data with a
  Gaussian background, `cstat` when both are Poisson);
- the model expression;
- priors that differ from the defaults;
- where results are written (the session directory).

## Tool order

1. `bayspec_open_session` with a working directory the user agrees to.
2. `bayspec_inspect_files` on the data folder. Show the proposed pairing
   of spectrum, background and response, the exposure and the response
   energy range, and confirm the pairing and `notc` with the user.
3. `bayspec_add_data_unit` for each detector, then `bayspec_build_data`.
4. `bayspec_list_models`, then `bayspec_build_model`.
5. `bayspec_describe_model`; agree on priors, values and frozen
   parameters, then apply them with `bayspec_update_params`.
6. `bayspec_setup_infer` to pair data with models.
7. `bayspec_preview_fit`, then `bayspec_run_maxlike`.
8. `bayspec_plot` to show the fit (the image is returned inline).
9. Offer `bayspec_export_script` at the end.

## Checks

Every tool returns `checks`. Relay each `warn` to the user verbatim. A
`block` means the call was refused: stop, explain it, and ask how to
proceed. Do not work around a block.

## Addresses

Parameters are addressed as `model/component/label` (e.g.
`m1/cpl/alpha`) or `unit/label` for data-side parameters (`me/sf`).
Get the exact addresses from `bayspec_describe_model` or the free
parameter list of `bayspec_setup_infer`.

## Results

A maximum-likelihood fit is a diagnostic: it reports the best fit but
leaves parameter values unchanged. Show the plot after each fit and
state the statistic per degree of freedom.
