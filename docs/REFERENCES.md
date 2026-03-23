# References

This repo is intentionally kept focused on the working local product code. The copied research/reference trees that were used during porting are not part of the main repo layout anymore.

## Upstream Sources

### `Aum08Desai/test-time-rl-discover-autoresearch`

- Repo: <https://github.com/Aum08Desai/test-time-rl-discover-autoresearch>
- This provided the original outer-loop structure, configs, and task framing.

### `trevin-creator/autoresearch-mlx`

- Repo: <https://github.com/trevin-creator/autoresearch-mlx>
- This provided the main reference point for adapting the inner training loop to MLX on Apple Silicon.

### `test-time-training/discover`

- Repo: <https://github.com/test-time-training/discover>
- Pinned revision used by this repo: `5df1a0ee9b04272ca33de0101ae64dd499e63f29`
- This provides the underlying TTT-Discover search and RL machinery that the local runner plugs into.
