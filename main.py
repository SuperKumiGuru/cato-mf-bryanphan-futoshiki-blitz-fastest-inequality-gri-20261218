#!/usr/bin/env python3
"""Futoshiki Blitz: bitmask domain solver with AC-3 queue + MRV branching.

Winner = least CPU time. Uses the approach described in brief.md as the fast reference.
"""


def popcount(x):
    b = 0
    while x:
        x &= x - 1
        b += 1
    return b


def lo_val(m):
    """Lowest possible value (1-based) in domain bitmask m, or 0 if empty."""
    if m == 0:
        return 0
    return (m & -m).bit_length()


def hi_val(m):
    """Highest possible value (1-based) in domain bitmask m, or 0 if empty."""
    if m == 0:
        return 0
    return m.bit_length()


def ac3_propagate(D, eq, N, full_mask):
    """Full AC-3 propagation. Returns False on contradiction. D and eq modified in place."""
    work = [(r, c) for r in range(N) for c in range(N) if D[r][c] != full_mask]
    while work:
        r, c = work.pop()
        
        dm = D[r][c]
        if dm == 0:
            return False
        
        lv = lo_val(dm)
        hv = hi_val(dm)
        
        # Unary: single value eliminates from row/cols peers and inequality neighbors
        if popcount(dm) == 1:
            elim_bit = dm
            for c2 in range(N):
                if c2 != c and (D[r][c2] & elim_bit):
                    D[r][c2] ^= elim_bit
                    work.append((r, c2))
            for r2 in range(N):
                if r2 != r and (D[r2][c] & elim_bit):
                    D[r2][c] ^= elim_bit
                    work.append((r2, c))
        
        # Binary propagation on inequalities
        for tr, tc, comp in eq[r][c]:
            td = D[tr][tc]
            if td == 0:
                return False
            
            tl_v = lo_val(td)
            th_v = hi_val(td)
            
            if comp == '<':
                # D[source] < D[target]: tighten target to > lo(source), source to < hi(target)
                # Target: remove values ≤ lv (must be strictly after lv)
                new_td = td & ~((1 << lv) - 1)
                if new_td != td:
                    D[tr][tc] = new_td
                    work.append((tr, tc))
                # Recompute target hi for source tightening
                th_v = hi_val(D[tr][tc])
                # Source: remove values ≥ th_v (must be strictly before th_v)
                if th_v > 1:
                    src_mask = ((1 << (th_v - 1)) - 1) & dm
                    if popcount(src_mask) == 0:
                        return False
                    if src_mask != dm:
                        D[r][c] = src_mask
                        work.append((r, c))
                else:
                    # max(target)=1 means source must be < 1 → contradiction
                    return False
            
            elif comp == '>':
                # D[source] > D[target]: tighten target to < hi(source), source to > lo(target)
                hv_src = hi_val(dm)
                new_td = (td & ((1 << (hv_src - 1)) - 1)) if hv_src > 1 else 0
                if new_td != td:
                    D[tr][tc] = new_td
                    work.append((tr, tc))
                # Recompute target lo for source tightening
                tl_v = lo_val(D[tr][tc])
                if tl_v > 0:
                    src_mask = dm & ~((1 << tl_v) - 1)
                    if popcount(src_mask) == 0:
                        return False
                    if src_mask != dm:
                        D[r][c] = src_mask
                        work.append((r, c))
                else:
                    # lo(target)=1 means source must be > 1, but with source already checked
                    new_dm = dm & ~1  # remove value 1
                    if popcount(new_dm) == 0 and popcount(dm) > 0:
                        return False
                    if new_dm != dm:
                        D[r][c] = new_dm
                        work.append((r, c))
    
    return True


def solve_one(N, givens, ineqs):
    """Solve one Futoshiki puzzle via AC-3 + backtracking with MRV."""
    full_mask = (1 << N) - 1
    
    D = [[full_mask] * N for _ in range(N)]
    
    # eq[r][c] contains (tr, tc, comp): D[r][c] < D[tr][tc] if comp=='<', > if '>'
    eq = [[[] for _ in range(N)] for _ in range(N)]
    for r1, c1, r2, c2 in ineqs:
        eq[r1][c1].append((r2, c2, '<'))
        eq[r2][c2].append((r1, c1, '>'))
    
    # Apply initial givens (unary constraint propagation)
    for r in range(N):
        for c in range(N):
            v = givens[r][c]
            if v:
                D[r][c] = 1 << (v - 1)
    
    # Run propagation from initial clues
    if not ac3_propagate(D, eq, N, full_mask):
        return None
    
    # Now solve via backtracking with MRV ordering and AC-3 restart
    depth_counter = [0]
    def backtrack(D, eq):
        """Try to fill remaining cells. Returns solved grid or None."""
        depth_counter[0] += 1
        if depth_counter[0] % 100 == 0:
            import sys
            print(f"Depth {depth_counter[0]} at (br,bc)", file=sys.stderr)
        # Find cell with fewest values (MRV), excluding given (singleton) cells
        best_val = N + 1
        best_rc = (-1, -1)
        for r in range(N):
            for c in range(N):
                pc = popcount(D[r][c])
                if 0 < pc < best_val:
                    best_val = pc
                    best_rc = (r, c)
        
        if best_rc == (-1, -1):
            # All cells assigned
            return [row[:] for row in D]
        
        br, bc = best_rc
        
        # Try each value (smallest first), smallest-value-first branching hint
        dm = D[br][bc]
        for val_bit in _iter_bits(dm):
            old_D = [row[:] for row in D]
            old_eq = [[list(l) for l in col] for col in eq]
            
            D[br][bc] = val_bit
            
            if ac3_propagate(D, eq, N, full_mask):
                result = backtrack(D, eq)
                if result is not None:
                    return result
            
            # Restore
            for r2 in range(N):
                D[r2] = old_D[r2][:]
            for r2 in range(N):
                eq[r2] = [list(l) for l in old_eq[r2]]
        
        return None
    
    def _iter_bits(m):
        """Iterate set bits from lowest to highest."""
        while m:
            low = m & -m  # lowest bit
            yield low
            m ^= low
    
    return backtrack(D, eq)


def solve():
    for fname in sorted(os.listdir('/input')):
        with open(f'/input/{fname}') as f:
            lines = [l.strip() for l in f if l.strip()]
        pos = 0
        
        def next_line():
            nonlocal pos
            ret = lines[pos]; pos += 1; return ret
        
        t = int(next_line())
        puzzles = []
        for _ in range(t):
            parts = next_line().split()
            N = int(parts[0])
            K = int(parts[1])
            grid_init = [list(map(int, next_line().split())) for _ in range(N)]
            ineqs = [tuple(map(int, next_line().split())) for _ in range(K)]
            puzzles.append((N, K, grid_init, ineqs))
        
        os.makedirs('/output', exist_ok=True)
        for pidx, (N, K, grid_init, ineqs) in enumerate(puzzles):
            sol = solve_one(N, grid_init, ineqs)
            if sol:
                with open(f'/output/{pidx}', 'w') as out:
                    for row in sol:
                        out.write(' '.join(map(str, row)) + '\n')


import os

# Run tests disabled during development  
# solve()
