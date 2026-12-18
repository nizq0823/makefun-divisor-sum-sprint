"""Divisor-sum sprint: sigma(n) for a batch of integers under 2**62.

The input file in /input holds a count followed by that many values;
answers land in the matching file under /output, one per line.

Strategy, cheapest test first:
  * a single gcd against the product of all primes up to 1000 reveals
    every small prime divisor at once;
  * whatever survives is settled by deterministic Miller-Rabin (base
    sets chosen by magnitude), perfect-power shortcuts, and Brent's
    variant of Pollard's rho for the genuinely hard composites;
  * finished answers are memoised, so repeats cost a dict lookup.
"""

import os
from itertools import groupby
from math import gcd, isqrt, prod

FIRST_PRIME = 2

# ---------------------------------------------------------------- sieve


def sieve_primes(ceiling):
    """All primes <= ceiling, via a bytearray Eratosthenes sieve."""
    flags = bytearray(b"\x01") * (ceiling + 1)
    flags[0] = flags[1] = 0
    for cand in range(FIRST_PRIME, isqrt(ceiling) + 1):
        if flags[cand]:
            span = range(cand * cand, ceiling + 1, cand)
            flags[cand * cand:ceiling + 1:cand] = b"\x00" * len(span)
    return [FIRST_PRIME] + [v for v in range(3, ceiling + 1, 2) if flags[v]]


PRIMES_TO_1000 = sieve_primes(1000)
QUICK_TRIAL = tuple(PRIMES_TO_1000[:12])          # cheap divisibility screen
PRIMORIAL_1000 = prod(PRIMES_TO_1000)             # gcd target for stripping

# ------------------------------------------------------------ primality

# Deterministic Miller-Rabin tiers: (exclusive bound, bases).  The last
# row is Sinclair's seven-base set, valid below 2**64 and therefore for
# every value this program can receive.
_MR_TIERS = (
    (3_215_031_751, (FIRST_PRIME, 3, 5, 7)),
    (341_550_071_728_321, (FIRST_PRIME, 3, 5, 7, 11, 13, 17)),
    (1 << 64, (FIRST_PRIME, 325, 9375, 28178, 450775, 9780504, 1795265022)),
)


def proven_prime(n):
    """True iff n is prime (exact for n < 2**64)."""
    if n < FIRST_PRIME:
        return False
    for p in QUICK_TRIAL:
        if n % p == 0:
            return n == p
    odd_part = n - 1
    twos = (odd_part & -odd_part).bit_length() - 1
    odd_part >>= twos
    bases = next(b for bound, b in _MR_TIERS if n < bound)
    for base in bases:
        witness = pow(base, odd_part, n)
        if witness in (1, n - 1):
            continue
        for _ in range(twos - 1):
            witness = witness * witness % n
            if witness == n - 1:
                break
        else:
            return False
    return True


# --------------------------------------------------------- factorisation


def brent_split(n):
    """A non-trivial divisor of composite n (Brent's Pollard rho)."""
    if n % FIRST_PRIME == 0:
        return FIRST_PRIME
    for seed in range(1, 100):
        tortoise = hare = seed
        step = seed
        batch = 128
        divisor = window = product = 1
        while divisor == 1:
            tortoise = hare
            for _ in range(window):
                hare = (hare * hare + step) % n
            done = 0
            while done < window and divisor == 1:
                checkpoint = hare
                for _ in range(min(batch, window - done)):
                    hare = (hare * hare + step) % n
                    product = product * (tortoise - hare) % n
                divisor = gcd(product, n)
                done += batch
            window *= 2
        if divisor == n:  # batch overshot: replay it one step at a time
            divisor = 1
            while divisor == 1:
                checkpoint = (checkpoint * checkpoint + step) % n
                divisor = gcd(tortoise - checkpoint, n)
        if divisor != n:
            return divisor
    return n


def collect_factors(n, bag):
    """Append the prime factors of n (with multiplicity) to bag."""
    if n == 1:
        return
    root = isqrt(n)
    if root * root == n:                      # perfect square: factor once
        mark = len(bag)
        collect_factors(root, bag)
        bag += bag[mark:]
        return
    approx = round(n ** (1.0 / 3.0))
    for cand in (approx - 1, approx, approx + 1):
        if cand > 1 and cand * cand * cand == n:   # perfect cube likewise
            mark = len(bag)
            collect_factors(cand, bag)
            bag += bag[mark:] * 2
            return
    if proven_prime(n):
        bag.append(n)
        return
    piece = brent_split(n)
    collect_factors(piece, bag)
    collect_factors(n // piece, bag)


# -------------------------------------------------------------- sigma(n)

_memo = {}


def _geometric(p, exponent):
    """1 + p + ... + p**exponent, the sigma contribution of p**exponent."""
    total = term = 1
    for _ in range(exponent):
        term *= p
        total += term
    return total


def divisor_sum(value):
    """sigma(value): sum of all positive divisors, memoised."""
    cached = _memo.get(value)
    if cached is not None:
        return cached

    leftover = value
    answer = 1

    # One gcd exposes every distinct prime factor <= 1000.
    shared = gcd(leftover, PRIMORIAL_1000)
    if shared > 1:
        distinct = []
        probe = shared
        for p in PRIMES_TO_1000:
            if probe == 1:
                break
            if p * p > probe:        # what remains of probe is itself prime
                distinct.append(probe)
                break
            if probe % p == 0:
                distinct.append(p)
                while probe % p == 0:
                    probe //= p
        for p in distinct:
            exponent = 0
            while leftover % p == 0:
                leftover //= p
                exponent += 1
            answer *= _geometric(p, exponent)

    if leftover > 1:
        if leftover <= 1_000_000:
            # No factor <= 1000 survived, yet leftover <= 1000**2, so it
            # cannot be composite: it is prime.
            answer *= leftover + 1
        else:
            bag = []
            collect_factors(leftover, bag)
            bag.sort()
            for prime, copies in groupby(bag):
                answer *= _geometric(prime, sum(1 for _ in copies))

    _memo[value] = answer
    return answer


# ------------------------------------------------------------------- I/O


def run():
    entry = os.listdir("/input")[0]
    with open(os.path.join("/input", entry), "rb") as handle:
        tokens = handle.read().split()
    count = int(tokens[0])
    values = map(int, tokens[1:count + 1])
    rendered = "\n".join(str(divisor_sum(v)) for v in values) + "\n"
    os.makedirs("/output", exist_ok=True)
    stem = entry[:-3] if entry.endswith(".in") else entry
    with open(os.path.join("/output", stem + ".out"), "w") as handle:
        handle.write(rendered)


if __name__ == "__main__":
    run()
