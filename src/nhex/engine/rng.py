import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def next_u64(s):
    s[0] += np.uint64(0x9E3779B97F4A7C15)
    z = s[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True, nogil=True)
def init(s, seed):
    s[0] = np.uint64(seed)
    next_u64(s)  # scramble step


@njit(cache=True, nogil=True)
def below(s, n):
    assert n > 0

    bound = np.uint64(n)
    threshold = (np.uint64(0) - bound) % bound

    while True:
        r = next_u64(s)
        if r >= threshold:
            return int(r % bound)


@njit(cache=True, nogil=True)
def shuffle(a, lo, hi, s):
    for i in range(hi - 1, lo, -1):
        j = lo + below(s, i - lo + 1)
        a[i], a[j] = a[j], a[i]
