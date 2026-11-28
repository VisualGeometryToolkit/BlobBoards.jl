# The training extension's tests

`BlobBoardsTrainingExt` loads only with its seven trigger packages (Lux, Optimisers, Enzyme, Reactant, NNlib,
TensorBoardLogger, Zygote), which are not dependencies of the test suite: `test/runtests.jl` does not run it. This
directory is its own test environment, outside the package's Pkg workspace so the workspace's root Manifest never
resolves Reactant or Enzyme. `runtests.jl` checks that the extension loads, and that its `TrainingConfig`, its
`OPTIMIZER_TAGS`, the Optimisers rules it builds and its descriptor network behave as documented. It needs no GPU and
no training data, and takes a few seconds once the environment is precompiled (the first instantiate and precompile of
Reactant and Enzyme take several minutes).

From the repository root:

```bash
julia --project=test/training -e 'using Pkg; Pkg.instantiate()'
julia --project=test/training test/training/runtests.jl
```

Its `Project.toml` takes the stack from the same `[sources]` as `test/Project.toml`; keep the two in step.

## On the cluster

The same two lines run in a Slurm job on any node of the vcai cluster, after `source /cluster/projects/vgtk/env-node.sh`
(Julia 1.13.4, a node-local depot in `$NODE_CACHE`): clone the repository to node-local storage, run the two lines from
its root, and remove the node-local clone as the job's last step.
