import os
import sys
from math import gcd, isqrt

# Primes up to 100 and their product (primorial).  One C-level gcd against
# the primorial tells us whether n has any prime factor <= 100, and if so
# exactly which ones, replacing a Python trial-division loop over all of
# them for every input.
_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)
_PRIMORIAL = 1
for _p in _PRIMES:
    _PRIMORIAL *= _p
del _p

# Deterministic Miller-Rabin base sets, each used only below its proven
# bound:
#   n < 2,047                -> {2}
#   n < 1,373,653            -> {2, 3}
#   n < 9,080,191            -> {31, 73}
#   n < 25,326,001           -> {2, 3, 5}
#   n < 3,215,031,751        -> {2, 3, 5, 7}
#   n < 4,759,123,141        -> {2, 7, 61}
#   n < 1,152,302,898,747    -> {2, 3, 5, 7, 11}
#   n < 2**64                -> {2, 325, 9375, 28178, 450775,
#                                9780504, 1795265022}
# Inputs are < 2**62, so the last set covers everything the tiers miss.
# is_prime() is only called on n > 100 with no prime factor <= 100, so no
# base is 0 mod n (in the last tier every base is < n as well, because the
# tier starts above 1.15e12 > 1795265022).
def is_prime(n):
    if n < 2047:
        bases = (2,)
    elif n < 1373653:
        bases = (2, 3)
    elif n < 9080191:
        bases = (31, 73)
    elif n < 25326001:
        bases = (2, 3, 5)
    elif n < 3215031751:
        bases = (2, 3, 5, 7)
    elif n < 4759123141:
        bases = (2, 7, 61)
    elif n < 1152302898747:
        bases = (2, 3, 5, 7, 11)
    else:
        bases = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
    d = n - 1
    s = ((d & -d).bit_length() - 1)
    d >>= s
    nm1 = n - 1
    for a in bases:
        x = pow(a, d, n)
        if x == 1 or x == nm1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == nm1:
                break
        else:
            return False
    return True


def _rho(n):
    """Pollard-Brent: return a nontrivial factor of composite n.

    Batch gcd every 128 steps.  If a polynomial/start pair collapses to
    gcd == n even after backtracking (some inputs do this for x^2+1 from
    2), retry with a different constant and start.
    """
    for c, y in ((1, 2), (2, 3), (3, 2), (5, 7), (7, 2), (11, 3),
                 (13, 5), (17, 2), (19, 7), (23, 3)):
        r = 1
        q = 1
        g = 1
        x = y
        ys = y
        while g == 1:
            x = y
            for _ in range(r):
                y = y * y % n + c
            k = 0
            while k < r and g == 1:
                ys = y
                lim = r - k
                if lim > 128:
                    lim = 128
                for _ in range(lim):
                    y = y * y % n + c
                    q = (q * (x - y)) % n
                g = gcd(q, n)
                k += 128
            r <<= 1
            if r > 1 << 24:
                g = n
                break
        if g == n:
            # Backtrack one step at a time from the last batch start.
            g = 1
            steps = 0
            while g == 1 and steps < 4096:
                ys = ys * ys % n + c
                g = gcd(x - ys, n)
                steps += 1
            if g == n or g == 1:
                continue
        return g
    # Practically unreachable; a plain trial-division fallback keeps the
    # program correct rather than looping forever.
    p = 101
    while p * p <= n:
        if n % p == 0:
            return p
        p += 2
    return n


_BATCH = 8


def _batch_rho(ns):
    """Split several composites with one Pollard-Brent run.

    Iterating y -> y^2+1 modulo N = prod(ns) runs the same polynomial
    modulo every ns[i] at once (projection mod a divisor), so the Python
    loop cost is shared: the batch finishes in about as many iterations
    as its single hardest member instead of the sum.  A batch gcd
    gcd(q, N) > 1 reveals, per member, either a proper factor, nothing
    yet (gcd 1: no difference in the batch shared a factor with it, so
    resetting q loses nothing), or a full collision (gcd == ns[i]),
    which is left as None for the caller to redo individually.  Split
    members are removed and x/y are projected onto the product of the
    rest, which preserves the sequence modulo each remaining member.
    """
    results = [None] * len(ns)
    remaining = list(range(len(ns)))
    modulus = 1
    for v in ns:
        modulus *= v
    y = 2
    r = 1
    q = 1
    while remaining:
        x = y
        for _ in range(r):
            y = y * y % modulus + 1
        k = 0
        while k < r and remaining:
            lim = r - k
            if lim > 64:
                lim = 64
            for _ in range(lim):
                y = y * y % modulus + 1
                q = (q * (x - y)) % modulus
            g = gcd(q, modulus)
            if g > 1:
                still = []
                for i in remaining:
                    gi = gcd(g, ns[i])
                    if gi == 1:
                        still.append(i)
                    elif gi < ns[i]:
                        results[i] = gi
                    # gi == ns[i]: full collision, fall back individually
                remaining = still
                if remaining:
                    modulus = 1
                    for i in remaining:
                        modulus *= ns[i]
                    x %= modulus
                    y %= modulus
                    q = 1
            k += 64
        r <<= 1
        if r > 1 << 20:
            break
    return results


def _sigmas(values):
    """sigma(v) for each v in values, factoring all of them together."""
    uniq = list(dict.fromkeys(values))
    facs = []
    pending = []
    for idx, x in enumerate(uniq):
        fac = {}
        n = x
        g = gcd(n, _PRIMORIAL)
        if g > 1:
            for p in _PRIMES:
                if g % p == 0:
                    e = 0
                    while n % p == 0:
                        n //= p
                        e += 1
                    fac[p] = e
                    g //= p
                    if g == 1 or n == 1:
                        break
        facs.append(fac)
        if n > 1:
            pending.append((n, 1, idx))
    # Remaining values have no prime factor <= 100.  Classify each as
    # prime (done), perfect square (isqrt, so squared large primes never
    # reach rho), or hard composite; split hard composites in batches.
    while pending:
        hard = []
        work = pending
        pending = []
        while work:
            m, mult, idx = work.pop()
            if is_prime(m):
                fac = facs[idx]
                fac[m] = fac.get(m, 0) + mult
                continue
            r = isqrt(m)
            if r * r == m:
                work.append((r, mult * 2, idx))
                continue
            hard.append((m, mult, idx))
        if not hard:
            break
        hard.sort(key=lambda t: -t[0])
        for start in range(0, len(hard), _BATCH):
            chunk = hard[start:start + _BATCH]
            if len(chunk) >= 3:
                factors = _batch_rho([m for m, _, _ in chunk])
            else:
                factors = [None] * len(chunk)
            for (m, mult, idx), d in zip(chunk, factors):
                if d is None:
                    d = _rho(m)
                pending.append((d, mult, idx))
                pending.append((m // d, mult, idx))
    by_value = {}
    for idx, x in enumerate(uniq):
        result = 1
        for p, e in facs[idx].items():
            if e == 1:
                result *= p + 1
            else:
                result *= (pow(p, e + 1) - 1) // (p - 1)
        by_value[x] = result
    return [by_value[v] for v in values]


def sigma(x):
    return _sigmas([x])[0]


def main():
    in_dir = "/input"
    name = None
    if os.path.isdir(in_dir):
        for entry in os.listdir(in_dir):
            if entry.endswith(".in"):
                name = entry
                break
    if name is not None:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
    else:
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    if nums:
        count = nums[0]
        values = nums[1:1 + count]
    else:
        values = []
    out = [str(s) for s in _sigmas(values)] if values else []
    text = "\n".join(out)
    if text:
        text += "\n"
    if name is not None:
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
