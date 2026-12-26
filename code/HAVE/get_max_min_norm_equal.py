#!/usr/bin/env python3
"""
get_max_min_norm_equal.py

Companion entry point for Min-Max score normalization across all 25 HAVE dimensions
with equal/single-sample normalization ENABLED by default (--equal-mode normalize,
mapping tied/single-sample dimensions where max == min to 0.5).

For the default mode that leaves equal/single-sample scores untouched (--equal-mode keep),
use get_max_min_norm.py.
"""
from get_max_min_norm import main

if __name__ == "__main__":
    main(default_equal_mode="normalize")
