"""
Vectorized (JAX) implementation of the Snake experiments.

64-bit integers are enabled so that the tile coders reproduce the reference
hash functions exactly (both use 64-bit arithmetic). Every floating-point
array in this package is created as float32, as in the reference code.
"""

import jax

jax.config.update("jax_enable_x64", True)
