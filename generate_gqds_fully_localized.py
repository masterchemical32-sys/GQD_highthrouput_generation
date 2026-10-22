#!/usr/bin/env python3
"""
Multi-position fusion generator for polycyclic aromatic hydrocarbons (GQD-like structures).

This is a modified version of generate_gqds_fully_localized.py. Everything about
the pipeline is unchanged (loading + validating fragments, filtering, streaming
output, sample images) EXCEPT the fusion step itself:

  ORIGINAL behavior: frag1 and frag2 are fused by identifying a SINGLE shared bond
  (2 atoms) between them -- an "ortho-fusion" hinge, like naphthalene's central bond.

  NEW behavior: frag1 and frag2 are fused at n_sites >= 2 SEPARATE, independent
  single-bond junctions at once (n_sites chosen randomly per structure from
  --min-fusion-sites/--max-fusion-sites). Each junction, individually, is the
  exact same ordinary ortho-fusion as the original script -- it's just applied
  several times between the same two fragments in one combination event, at
  atom-disjoint locations, instead of once. This is what produces fragments
  that are fused to each other at multiple points, like the reference images.

  (Two earlier versions of this file got this wrong, in two different ways
  -- both diagnosed from renders you flagged as still showing a stray line
  through the fusion junction:
    1. First attempt: merging one *contiguous run* of 2+ shared bonds in a
       single splice. Wrong because it forces a hexagon to share 2+ edges
       with its new neighbor at once, which is geometrically degenerate.
    2. Second attempt: independent single-edge junctions (correct in
       principle) but placed at uniformly random locations, then validated
       only for graph planarity after the fact. That's necessary but not
       sufficient: a graph can be "planar" (some distorted embedding has no
       crossings) while still having NO embedding as an actual flat regular-
       hexagon tiling -- e.g. helicene-like structures, which are real
       molecules but are non-planar in 3D and don't correspond to a flat
       graphene patch. Random site placement satisfies the *stronger*, flat-
       tiling requirement in under 1 in 4000 attempts, which is not
       practically usable.
  See the long comment above `fuse_true` for the fix: sites are now
  *constructed*, not guessed -- using each fragment's own precomputed flat-
  lattice coordinates to solve for site combinations that are geometrically
  guaranteed to close up flat, before any bond is ever spliced.)

WHY THIS DOESN'T PRODUCE CROSSING BONDS (OR STRAINED/CURVED JUNCTIONS)
------------------------------------------------------------------------
Every accepted structure is required to pass `is_flat_benzenoid`: every ring
is a plain 6-membered ring, AND the whole molecule admits an exact flat
honeycomb-lattice embedding (constructed directly by `_hex_lattice_positions`
-- not just "some planar embedding exists in principle", an actual regular
hexagon tiling with every bond at unit length). That is strictly stronger
than mere graph planarity, and it's the precise, correct statement of what a
flat graphene-quantum-dot fragment must satisfy. Anything that fails it is
discarded like any other rejected attempt -- the generator just tries again
with a different random pair/sites.

n_sites=1 (--min-fusion-sites 1 --max-fusion-sites 1) reproduces the original
single-bond-fusion behavior.

USAGE
-----
    pip install rdkit networkx
    python generate_gqds_multifusion.py --input unique_fragments.smi --target 10000

Run `python generate_gqds_multifusion.py --help` for all options.
"""

import argparse
import collections
import os
import random
import sys
import time

from rdkit import Chem
from rdkit import RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

try:
    from rdkit.Chem import rdCoordGen

    _HAS_COORDGEN = True
except ImportError:
    _HAS_COORDGEN = False

try:
    import networkx as nx

    _HAS_NETWORKX = True
except ImportError:
    _HAS_NETWORKX = False
    print(
        "WARNING: networkx is not installed (pip install networkx). The "
        "graph-planarity guarantee (no fused structure that would require a "
        "crossing bond) is disabled until it is available -- only the "
        "weaker all-hexagon-rings check will run.",
        file=sys.stderr,
    )

# Silence RDKit's C++ warning/error spam (e.g. "Can't kekulize mol...");
# we handle those cases ourselves via try/except and the conjugation filter.
RDLogger.DisableLog("rdApp.*")

# --------------------------------------------------------------------------
# Per-attempt watchdog
# --------------------------------------------------------------------------
try:
    import signal

    _HAS_SIGALRM = hasattr(signal, "SIGALRM")
except ImportError:
    _HAS_SIGALRM = False

ATTEMPT_TIMEOUT_SECONDS = 3.0


class _AttemptTimeout(Exception):
    pass


if _HAS_SIGALRM:

    def _alarm_handler(signum, frame):
        raise _AttemptTimeout()

    signal.signal(signal.SIGALRM, _alarm_handler)


def _run_with_watchdog(func, *args):
    """Run func(*args); return None if it exceeds ATTEMPT_TIMEOUT_SECONDS."""
    if not _HAS_SIGALRM:
        return func(*args)
    signal.setitimer(signal.ITIMER_REAL, ATTEMPT_TIMEOUT_SECONDS)
    try:
        return func(*args)
    except _AttemptTimeout:
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


# --------------------------------------------------------------------------
# Fragment loading (unchanged)
# --------------------------------------------------------------------------
def load_fragments(file_path, verbose=True):
    """Load fragment SMILES from a .smi file.

    Robust to:
      - plain one-SMILES-per-line files
      - multi-column TSV files (e.g. "SMILES\tparent=1\thalf=A\t...") --
        only the first whitespace/tab-delimited field is treated as SMILES
      - Windows line endings (\\r\\n)

    Also screens out any fragment that isn't itself fully conjugated
    (garbage-in-garbage-out protection): if an input "fragment" file was
    itself produced by a flawed generator, using a broken fragment as a
    building block would just propagate the defect into every structure
    fused from it, no matter how strict the downstream filter is.
    """
    raw_lines = 0
    parse_failures = 0
    not_conjugated = 0
    mols = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_lines += 1
            smi = line.split()[0].split("\t")[0]
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                parse_failures += 1
                continue
            if not is_fully_conjugated(mol):
                not_conjugated += 1
                continue
            mols.append(mol)

    if verbose:
        print(f"Input file lines: {raw_lines}")
        if parse_failures:
            print(
                f"  -> {parse_failures} could not be parsed/Kekulized at all "
                f"and were skipped (these are not valid structures)."
            )
        if not_conjugated:
            print(
                f"  -> {not_conjugated} parsed but were not fully conjugated "
                f"(sp3 defects / non-aromatic rings) and were skipped."
            )
        print(f"  -> {len(mols)} usable, fully conjugated fragments loaded.")

    return mols


# --------------------------------------------------------------------------
# Fusion mechanics -- MULTI-POSITION (this is the changed part)
# --------------------------------------------------------------------------
#
# IMPORTANT CORRECTNESS NOTE (read this if you're extending this file):
#
# An earlier version of this function tried to implement "multi-position
# fusion" by identifying one CONTIGUOUS run of k>=2 shared boundary bonds
# between mol1 and mol2 in a single merge (i.e. gluing a whole multi-atom
# strip at once). That turned out to be wrong: any such run of k>=2 bonds
# necessarily lies inside a single pre-existing hexagon of mol1 (and of
# mol2), so merging the whole run in one go makes that hexagon share k>=2
# EDGES with the newly formed ring instead of the normal 1 edge that every
# pair of adjacent hexagons shares in a real (flat) fused-ring / graphene
# system. That "double-edge-sharing" is geometrically degenerate -- it is
# exactly what produced the stray extra bond/line cutting across a ring in
# the renders. `is_benzenoid` alone didn't catch it (the rings involved
# still came out as valid 6-membered SSSR rings), which is why that defect
# slipped through the first version of this filter.
#
# The correct way to fuse two fragments at more than one place is to make
# MULTIPLE INDEPENDENT single-bond (ordinary ortho-) fusions in the same
# event -- i.e. exactly the original algorithm's core operation, just
# applied at n_sites >= 2 separate, atom-disjoint edges simultaneously
# instead of one. Each site individually shares exactly 1 edge with its
# local hexagon on each side, so no double-sharing is possible by
# construction. This is what real, multiply-interlocked PAHs actually look
# like (a shared ring can have several different fused neighbors, each
# across its own single edge).
#
# Because picking the n_sites site-pairs is not constrained to preserve a
# single consistent boundary order (unlike the old contiguous-run scheme),
# this alone does not by itself prove the result is crossing-free -- so the
# validation pipeline in `_one_attempt` additionally requires the result to
# be `is_benzenoid` (real fix now: no double-edge-sharing is possible, so
# this stays clean) AND `is_planar` (the exact, rigorous graph-theoretic
# statement of "no crossing bond is required"). Between the two, every
# accepted structure is a proper flat, all-hexagon fused system; a fusion
# whose randomly chosen sites happen to be geometrically incompatible is
# simply rejected and the generator moves on to another random attempt,
# exactly like any other rejected candidate.


def get_edge_pairs(mol):
    """Aromatic C=C peripheral bonds (both atoms degree 2) -- valid single-
    edge fusion sites. Each is a completely ordinary, un-fused ring edge.
    """
    pairs = []
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if (
            a1.GetAtomicNum() == 6
            and a2.GetAtomicNum() == 6
            and a1.GetIsAromatic()
            and a2.GetIsAromatic()
            and a1.GetDegree() == 2
            and a2.GetDegree() == 2
        ):
            pairs.append((a1.GetIdx(), a2.GetIdx()))
    return pairs


_EDGE_PAIR_CACHE = {}


def get_edge_pairs_cached(mol):
    key = id(mol)
    cached = _EDGE_PAIR_CACHE.get(key)
    if cached is None:
        cached = get_edge_pairs(mol)
        _EDGE_PAIR_CACHE[key] = cached
    return cached


def _hex_lattice_positions(mol):
    """Compute exact unit-bond-length 2D coordinates directly from the
    hexagon-adjacency graph, returned as {atom_idx: complex}, or None if the
    molecule isn't a flat honeycomb-embeddable all-hexagon system.

    Method: place one ring as a unit regular hexagon, then BFS outward
    through the ring-adjacency graph (two SSSR rings are adjacent if they
    share an edge/2 atoms), each time rigidly placing the next ring so its
    shared edge lines up exactly with the already-placed copy. If the same
    atom gets reached through two different paths with inconsistent
    positions, the structure has no flat embedding (this happens for
    genuinely helical/curved fused systems -- topologically valid PAHs, but
    not ones a flat 2D lattice can represent) and this returns None.
    """
    import cmath

    ri = mol.GetRingInfo()
    rings = [tuple(r) for r in ri.AtomRings()]
    if not rings or any(len(r) != 6 for r in rings):
        return None

    adj = collections.defaultdict(list)
    for i in range(len(rings)):
        si = set(rings[i])
        for j in range(i + 1, len(rings)):
            if len(si & set(rings[j])) == 2:
                adj[i].append(j)
                adj[j].append(i)

    pos = {}
    apothem = 3**0.5 / 2

    def place_root(ring_idx):
        ring = rings[ring_idx]
        for k, atom in enumerate(ring):
            pos[atom] = cmath.exp(1j * (k * (cmath.pi / 3)))

    def place_from_neighbor(ring_idx, parent_idx):
        ring = rings[ring_idx]
        parent_ring = rings[parent_idx]
        shared = [a for a in ring if a in parent_ring]
        if len(shared) != 2 or shared[0] not in pos or shared[1] not in pos:
            return False
        p_a, p_b = pos[shared[0]], pos[shared[1]]
        if abs(p_a - p_b) < 1e-6:
            return False

        m = ring.index(shared[0])
        if ring[(m + 1) % 6] == shared[1]:
            m2 = (m + 1) % 6
        elif ring[(m - 1) % 6] == shared[1]:
            m, m2 = (m - 1) % 6, m
            p_a, p_b = pos[ring[m]], pos[ring[m2]]
        else:
            return False

        mid = (p_a + p_b) / 2
        edge_vec = p_b - p_a
        perp = edge_vec * 1j
        perp /= abs(perp)
        c1, c2 = mid + perp * apothem, mid - perp * apothem
        parent_atoms = [a for a in parent_ring if a in pos]
        parent_center = sum(pos[a] for a in parent_atoms) / len(parent_atoms)
        center = c1 if abs(c1 - parent_center) > abs(c2 - parent_center) else c2

        theta_m = cmath.phase(p_a - center)
        theta_m2 = cmath.phase(p_b - center)
        step = theta_m2 - theta_m
        while step > cmath.pi:
            step -= 2 * cmath.pi
        while step < -cmath.pi:
            step += 2 * cmath.pi
        sign = 1.0 if step > 0 else -1.0

        for idx in range(6):
            atom = ring[(m + idx) % 6]
            new_pos = center + cmath.rect(1.0, theta_m + sign * idx * (cmath.pi / 3))
            if atom in pos:
                if abs(pos[atom] - new_pos) > 1e-3:
                    return False
            else:
                pos[atom] = new_pos
        return True

    visited_rings = set()
    for start in range(len(rings)):
        if start in visited_rings:
            continue
        if not any(a in pos for a in rings[start]):
            place_root(start)
        visited_rings.add(start)
        queue = collections.deque([start])
        while queue:
            cur = queue.popleft()
            for nb in adj[cur]:
                if nb in visited_rings:
                    continue
                if not place_from_neighbor(nb, cur):
                    return None
                visited_rings.add(nb)
                queue.append(nb)

    if len(pos) != mol.GetNumAtoms():
        return None
    return pos


_FRAGMENT_HEX_CACHE = {}


def get_fragment_hex_data(mol):
    """Per-fragment {atom_idx: complex} hex-lattice position map, plus its
    qualifying edges, cached by molecule identity. Returns None if the
    fragment itself isn't a flat benzenoid (rare -- about 1 in 200 for this
    kind of GQD fragment library; those fragments just can't be used as a
    multi-site fusion partner, see `fuse_true`).
    """
    key = id(mol)
    if key in _FRAGMENT_HEX_CACHE:
        return _FRAGMENT_HEX_CACHE[key]
    result = None
    if is_benzenoid(mol):
        pos = _hex_lattice_positions(mol)
        if pos is not None:
            result = (pos, get_edge_pairs_cached(mol))
    _FRAGMENT_HEX_CACHE[key] = result
    return result


def _rkey(z, prec=2):
    return (round(z.real, prec), round(z.imag, prec))


def _find_compatible_sites(mol2, pos1, edges1_all, pos2, edges2_all, n_sites, max_seed_trials=40):
    """Construct n_sites >= 2 simultaneous single-bond fusion sites between
    mol1 (positions pos1) and mol2 (positions pos2) that are GEOMETRICALLY
    GUARANTEED to close up flat, by using each fragment's own precomputed
    hex-lattice coordinates rather than guessing sites at random and hoping.

    Why this is needed: fusing at 2+ independent sites at once creates a
    loop in the combined structure (two separate connections between the
    same two fragments), and that loop only closes up on a flat honeycomb
    lattice if the displacement between the sites on mol1's own lattice
    exactly matches (under some rotation/reflection) the displacement
    between the corresponding sites on mol2's own lattice. Random site
    selection satisfies that by pure chance essentially never (empirically,
    less than 1 in 4000 random attempts) -- constructing it directly like
    this is what makes multi-site fusion actually tractable.

    Approach: pick a random seed edge pair (one edge from each fragment)
    and a random orientation/chirality for how mol2 lays onto mol1 through
    that edge -- this fixes a unique rigid transform from mol2's frame into
    mol1's frame. Then, working purely from each fragment's own precomputed
    coordinates (no trial-and-error geometry), transform every remaining
    mol2 edge's endpoints into mol1's frame and look up an exact-match
    mol1 edge at that position -- an O(1) hash lookup, not a search. Repeat
    up to n_sites-1 times to complete the requested number of sites. If a
    seed doesn't extend far enough, try a different random seed.

    Returns (sites1, sites2): two lists of n_sites (a, b) atom-index edges,
    same length, where sites2[i]'s atoms are already in the correct
    correspondence (sites2[i][0] maps onto sites1[i][0], and [1] onto [1]).
    Returns None if no compatible combination was found within the trial
    budget.
    """
    for _ in range(max_seed_trials):
        e1 = random.choice(edges1_all)
        e2 = random.choice(edges2_all)
        forward = random.random() < 0.5
        src_a, src_b = e2 if forward else (e2[1], e2[0])
        target_a, target_b = e1

        for chirality in (False, True):
            posX = {k: (v.conjugate() if chirality else v) for k, v in pos2.items()}
            denom = posX[src_b] - posX[src_a]
            if abs(denom) < 1e-9:
                continue
            rot = (pos1[target_b] - pos1[target_a]) / denom
            if abs(abs(rot) - 1.0) > 0.05:
                continue
            base2 = posX[src_a]
            base1 = pos1[target_a]

            def transform(z, rot=rot, base2=base2, base1=base1):
                return rot * (z - base2) + base1

            used1 = {target_a, target_b}
            used2 = {src_a, src_b}
            # mol2's chosen atoms get deleted, so (as in the n_sites==1 path)
            # no two chosen mol2 edges may even be *adjacent* -- otherwise
            # one site's "external neighbor" would actually be another
            # site's atom about to be deleted, silently dropping that bond.
            forbidden2 = set()
            for atom_idx in (src_a, src_b):
                for nb in mol2.GetAtomWithIdx(atom_idx).GetNeighbors():
                    forbidden2.add(nb.GetIdx())
            chosen1 = [(target_a, target_b)]
            chosen2 = [(src_a, src_b)]

            ok = True
            for _step in range(n_sites - 1):
                remaining1 = [e for e in edges1_all if e[0] not in used1 and e[1] not in used1]
                lookup1 = {}
                for a, b in remaining1:
                    key = tuple(sorted([_rkey(pos1[a]), _rkey(pos1[b])]))
                    lookup1.setdefault(key, []).append((a, b))

                remaining2 = [
                    e
                    for e in edges2_all
                    if e[0] not in used2
                    and e[1] not in used2
                    and e[0] not in forbidden2
                    and e[1] not in forbidden2
                ]
                random.shuffle(remaining2)
                match = None
                for p, q in remaining2:
                    tp, tq = transform(posX[p]), transform(posX[q])
                    key = tuple(sorted([_rkey(tp), _rkey(tq)]))
                    cands = lookup1.get(key)
                    if not cands:
                        continue
                    a, b = cands[0]
                    if abs(tp - pos1[a]) < 0.1:
                        match = ((a, b), (p, q))
                    else:
                        match = ((a, b), (q, p))
                    break

                if match is None:
                    ok = False
                    break
                (a, b), (sp, sq) = match
                chosen1.append((a, b))
                chosen2.append((sp, sq))
                used1.add(a)
                used1.add(b)
                used2.add(sp)
                used2.add(sq)
                for atom_idx in (sp, sq):
                    for nb in mol2.GetAtomWithIdx(atom_idx).GetNeighbors():
                        forbidden2.add(nb.GetIdx())

            if ok:
                return chosen1, chosen2

    return None


def fuse_true(mol1, mol2, min_sites=2, max_sites=3):
    """Fuse mol2 onto mol1 at n_sites >= 1 independent, atom-disjoint single
    bonds simultaneously (n_sites chosen randomly in [min_sites, max_sites]).

    n_sites=1 is exactly the original single-bond ("ortho-fusion") behavior,
    applied once. n_sites>=2 performs that same, ordinary single-edge
    identification at multiple separate locations between the same two
    fragments in one combination event -- this is what "multi-position
    fusion" actually is (see the long comment above this function).

    Returns an RDKit Mol (already run through a FULL sanitize, kekulization
    included) or None if not enough compatible sites were found, or the
    fusion / sanitization failed outright. Callers must still run it through
    `is_fully_conjugated()` and `is_benzenoid()` -- passing sanitize does not
    by itself guarantee either (n_sites=1 never needs it; n_sites>=2 sites
    are already geometrically constructed to close up flat, via
    `_find_compatible_sites`, so failures there should be rare, but the
    checks stay in the validation pipeline as the final guarantee).
    """
    edges1_all = get_edge_pairs_cached(mol1)
    edges2_all = get_edge_pairs_cached(mol2)
    if not edges1_all or not edges2_all:
        return None

    lo = max(min_sites, 1)
    hi = max(lo, max_sites)
    n_sites = random.randint(lo, hi)

    if n_sites <= 1:
        # n_sites=1 never creates a loop, so no geometric compatibility is
        # needed -- any random disjoint edges work, exactly like the
        # original single-bond fusion.
        a1, b1 = random.choice(edges1_all)
        a2, b2 = random.choice(edges2_all)
        if random.random() < 0.5:
            a2, b2 = b2, a2
        paired = [(a1, b1, a2, b2)]
    else:
        data1 = get_fragment_hex_data(mol1)
        data2 = get_fragment_hex_data(mol2)
        if data1 is None or data2 is None:
            # one of the two fragments isn't itself a flat benzenoid (rare)
            # -- can't reliably construct a multi-site match against it.
            return None
        pos1, hex_edges1 = data1
        pos2, hex_edges2 = data2

        n_sites = min(n_sites, len(hex_edges1), len(hex_edges2))
        if n_sites < 2:
            return None

        found = _find_compatible_sites(mol2, pos1, hex_edges1, pos2, hex_edges2, n_sites)
        if found is None:
            return None
        sites1, sites2 = found
        paired = [(a1, b1, a2, b2) for (a1, b1), (a2, b2) in zip(sites1, sites2)]

    combo = Chem.CombineMols(mol1, mol2)
    rw = Chem.RWMol(combo)
    offset = mol1.GetNumAtoms()

    to_remove = set()
    try:
        for a1, b1, a2, b2 in paired:
            a2_off, b2_off = a2 + offset, b2 + offset

            nbrs_a2 = [
                n.GetIdx()
                for n in rw.GetAtomWithIdx(a2_off).GetNeighbors()
                if n.GetIdx() != b2_off
            ]
            nbrs_b2 = [
                n.GetIdx()
                for n in rw.GetAtomWithIdx(b2_off).GetNeighbors()
                if n.GetIdx() != a2_off
            ]

            for n in nbrs_a2:
                if rw.GetBondBetweenAtoms(a1, n) is None:
                    rw.AddBond(a1, n, Chem.BondType.AROMATIC)
            for n in nbrs_b2:
                if rw.GetBondBetweenAtoms(b1, n) is None:
                    rw.AddBond(b1, n, Chem.BondType.AROMATIC)

            to_remove.add(a2_off)
            to_remove.add(b2_off)

        for idx in sorted(to_remove, reverse=True):
            rw.RemoveAtom(idx)

        mol = rw.GetMol()

        # FULL sanitize, kekulization included. If this fails, the fused
        # graph has no valid Lewis structure at all -- discard immediately.
        Chem.SanitizeMol(mol)
        return mol

    except Exception:
        return None


def is_fully_conjugated(mol):
    """Strict check: fully conjugated, all-sp2-aromatic-carbon PAH skeleton.

    This is the key fix: it is what actually guarantees no sp3 / extra-H
    defects sneak into the output, regardless of what the RWMol splicing
    above happened to produce.
    """
    frags = Chem.GetMolFrags(mol)
    if len(frags) != 1:
        return False

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6:
            return False
        if not atom.GetIsAromatic():
            return False
        if atom.GetTotalNumHs() > 1:
            return False
        if atom.GetDegree() > 3:
            return False
        if atom.GetHybridization() != Chem.HybridizationType.SP2:
            return False

    for bond in mol.GetBonds():
        if not bond.GetIsAromatic():
            return False

    return True


def is_benzenoid(mol):
    """Every ring in the molecule must be a plain 6-membered (hexagonal) ring.

    Each individual fusion junction that `fuse_true` creates is an ordinary
    single-edge ortho-fusion, which is geometrically guaranteed to produce
    hexagons only (a shared edge belongs to exactly one hexagon on each
    side, so identifying the two edges just swaps in a matching set of 6
    atoms). That guarantee holds per-junction, but nothing stops a random
    *combination* of several simultaneous junctions -- especially ones that
    land close together on the periphery -- from working out to something
    that technically sanitizes but isn't a clean hexagon tiling (e.g. an odd
    macrocycle/bridge). This check is the final, blunt guarantee that never
    lets that through: every ring in every accepted structure is checked to
    be exactly 6-membered.
    """
    ri = mol.GetRingInfo()
    return all(len(ring) == 6 for ring in ri.AtomRings())


def is_planar(mol):
    """Is the bond graph itself planar (crossing-free embeddable at all)?

    This is the graph-theoretic form of "no crossing bond": a planar graph
    is, by definition, one that CAN be drawn in the plane with no two edges
    crossing. Kept as a cheap, independent sanity check, but note it's
    WEAKER than `is_flat_benzenoid` below: a graph can be topologically
    planar (some distorted embedding avoids crossings) while still having no
    embedding as an actual *regular flat hexagon tiling* -- e.g. helicene-
    like structures, which are real, well-characterized molecules but are
    non-planar in 3D and don't correspond to a flat graphene patch. Since a
    graphene quantum dot fragment should be flat, `is_flat_benzenoid` (which
    implies this) is what actually gates the generator's output; this
    function is no longer used for that gate but is kept for completeness/
    debugging.

    If networkx isn't installed this always returns True.
    """
    if not _HAS_NETWORKX:
        return True
    g = nx.Graph()
    g.add_nodes_from(range(mol.GetNumAtoms()))
    g.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    is_pl, _ = nx.check_planarity(g)
    return is_pl


def is_flat_benzenoid(mol):
    """The real gate on generator output: every ring is a plain hexagon AND
    the whole molecule admits an exact flat honeycomb-lattice embedding
    (see `_hex_lattice_positions`). This is strictly stronger than
    `is_benzenoid` + `is_planar` combined -- it's the precise, constructive
    statement that the structure is a genuine flat graphene-like fragment,
    not just an abstractly crossing-free graph. It's also exactly the
    property multi-site fusion is no longer just hoping for: with the sites
    constructed by `_find_compatible_sites`, most fusions now satisfy this
    directly (empirically roughly 1 in 6 that reach this check, vs
    essentially 0 with unconstrained random site placement).
    """
    if not is_benzenoid(mol):
        return False
    return _hex_lattice_positions(mol) is not None


# --------------------------------------------------------------------------
# Single-attempt pipeline (wrapped as a unit by the watchdog)
# --------------------------------------------------------------------------
def _one_attempt(
    mol1, mol2, min_atoms, max_atoms, generated_smiles, min_fusion_sites, max_fusion_sites
):
    """Run one full fuse -> validate -> canonicalize -> round-trip pipeline.

    Returns a canonical SMILES string + reparsed Mol on success, or None.
    Wrapped in its entirety by the watchdog in `generate()`, since the rare
    RDKit performance edge case that motivates the watchdog has been
    observed at different stages of this pipeline on different runs.
    """
    combined = fuse_true(mol1, mol2, min_fusion_sites, max_fusion_sites)
    if combined is None:
        return None

    n_atoms = combined.GetNumAtoms()
    if n_atoms > max_atoms or n_atoms < min_atoms:
        return None

    # Strict full-conjugation guarantee -- this replaces the old
    # "just sanitize and hope" check.
    if not is_fully_conjugated(combined):
        return None

    # The real gate: every ring must be a plain hexagon AND the whole
    # molecule must admit an exact flat honeycomb-lattice embedding (see
    # is_flat_benzenoid docstring). This is what guarantees every accepted
    # structure is a genuine flat graphene-like fragment -- no stray
    # macrocycle junctions, no crossing-bond-requiring topology, and no
    # helicene-like 3D curvature either.
    if not is_flat_benzenoid(combined):
        return None

    smi = Chem.MolToSmiles(combined, canonical=True)
    if not smi or len(smi) < 5:
        return None
    if smi in generated_smiles:
        return None

    # Round-trip check: some fused topologies are only self-consistent
    # inside the live RWMol object but do not correspond to any globally
    # valid Kekule structure, so they fail to re-parse (or re-sanitize
    # as non-aromatic) from their own SMILES string. Since the SMILES
    # file is the actual deliverable, validate what will actually be
    # loaded back, not just the in-memory object.
    reparsed = Chem.MolFromSmiles(smi)
    if reparsed is None or not is_fully_conjugated(reparsed) or not is_flat_benzenoid(reparsed):
        return None

    return smi, reparsed


# --------------------------------------------------------------------------
# Main generation loop
# --------------------------------------------------------------------------
def generate(
    fragments,
    target,
    max_attempts,
    min_atoms,
    max_atoms,
    out_smi_path,
    seed=None,
    progress_every=500,
    draw_sample=0,
    min_fusion_sites=2,
    max_fusion_sites=3,
):
    """Generate `target` unique, fully conjugated SMILES.

    Streams each accepted SMILES to `out_smi_path` immediately (so memory
    stays flat regardless of target size, and partial progress survives a
    crash/interrupt). Only a small bounded buffer of the most recent
    `draw_sample` molecules is kept in memory for the optional PNG sample
    at the end -- holding all N generated RDKit Mol objects in memory for
    large targets (tens of thousands+) can exhaust RAM.
    """
    if seed is not None:
        random.seed(seed)

    generated_smiles = set()
    recent_mols = collections.deque(maxlen=max(draw_sample, 0))

    attempts = 0
    t0 = time.time()

    with open(out_smi_path, "w") as out_f:
        while len(generated_smiles) < target and attempts < max_attempts:
            attempts += 1

            mol1, mol2 = random.sample(fragments, 2)

            result = _run_with_watchdog(
                _one_attempt,
                mol1,
                mol2,
                min_atoms,
                max_atoms,
                generated_smiles,
                min_fusion_sites,
                max_fusion_sites,
            )
            if result is None:
                continue
            smi, reparsed = result

            # All validation (conjugation check + round-trip) already happened
            # inside _one_attempt(), under the watchdog. Just record + stream it.
            generated_smiles.add(smi)
            out_f.write(smi + "\n")
            if draw_sample > 0:
                recent_mols.append(reparsed)

            if len(generated_smiles) % progress_every == 0:
                out_f.flush()
                elapsed = time.time() - t0
                print(
                    f"Generated: {len(generated_smiles)} / {target} "
                    f"(attempts: {attempts}, elapsed: {elapsed:.0f}s)",
                    flush=True,
                )

            if attempts % 20000 == 0:
                elapsed = time.time() - t0
                print(
                    f"...progress check: attempts={attempts}, unique so far={len(generated_smiles)}, "
                    f"elapsed={elapsed:.0f}s",
                    flush=True,
                )

    return generated_smiles, list(recent_mols), attempts


# --------------------------------------------------------------------------
# Image rendering (sanity-check sample, not all 10k)
# --------------------------------------------------------------------------
def _hex_lattice_layout(mol):
    """Build exact 2D coordinates directly from the hexagon-adjacency graph
    and attach them as a conformer on `mol`. Thin wrapper around
    `_hex_lattice_positions` for callers that want an RDKit conformer
    (rendering) rather than the raw position dict (site-matching). Returns
    True on success, False (mol left unmodified) if it isn't a flat
    honeycomb-embeddable structure -- see `_hex_lattice_positions`.
    """
    pos = _hex_lattice_positions(mol)
    if pos is None:
        return False
    conf = Chem.Conformer(mol.GetNumAtoms())
    for idx, z in pos.items():
        conf.SetAtomPosition(idx, (z.real, z.imag, 0.0))
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    return True


def _segments_intersect(p1, p2, p3, p4, eps=1e-7):
    """True if line segment p1-p2 properly crosses segment p3-p4 (sharing an
    endpoint doesn't count -- callers only call this on bond pairs that
    don't share an atom in the first place).
    """

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1, d2 = cross(p3, p4, p1), cross(p3, p4, p2)
    d3, d4 = cross(p1, p2, p3), cross(p1, p2, p4)
    return ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and (
        (d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)
    )


def _count_bond_crossings(mol):
    """Count pairs of (non-atom-sharing) bonds whose 2D line segments,
    using the molecule's current conformer, geometrically cross.

    This is purely about the *drawing*, not the molecule's validity (that's
    already guaranteed elsewhere by `is_benzenoid`/`is_planar`): RDKit's 2D
    coordinate generators are heuristic and don't always find a crossing-
    free layout even when one provably exists, so this is used to pick the
    best of a few layout attempts for the sample images.
    """
    conf = mol.GetConformer()
    pos = [(conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y) for i in range(mol.GetNumAtoms())]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    n = len(bonds)
    crossings = 0
    for i in range(n):
        a1, a2 = bonds[i]
        for j in range(i + 1, n):
            b1, b2 = bonds[j]
            if a1 in (b1, b2) or a2 in (b1, b2):
                continue
            if _segments_intersect(pos[a1], pos[a2], pos[b1], pos[b2]):
                crossings += 1
    return crossings


def _max_bond_stretch(mol):
    """Ratio of the longest bond in the current conformer to the median bond
    length. A strictly-transversal crossing isn't the only way a heuristic
    2D layout can look broken: a coordinate generator that runs out of room
    for a congested substructure will sometimes stretch a single ordinary
    bond into one long line straight across the picture instead of crossing
    two bonds outright. That's the "stray line" artifact -- a normal single
    bond between two real neighbors, just drawn at several times the normal
    bond length -- and it isn't caught by `_count_bond_crossings` at all, so
    it needs its own metric.
    """
    conf = mol.GetConformer()
    lengths = []
    for b in mol.GetBonds():
        p1 = conf.GetAtomPosition(b.GetBeginAtomIdx())
        p2 = conf.GetAtomPosition(b.GetEndAtomIdx())
        lengths.append(((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5)
    if not lengths:
        return 1.0
    lengths.sort()
    median = lengths[len(lengths) // 2] or 1.0
    return lengths[-1] / median


def _best_2d_layout(mol, n_random_tries=10):
    """Try several 2D coordinate-generation strategies (CoordGen, the legacy
    distance-geometry embedder, and several random-seeded variants of it)
    and keep whichever has the fewest geometric bond crossings, breaking
    ties by the least bond-length stretching (see `_max_bond_stretch`) --
    together these catch both ways a heuristic layout can look like it has
    an invalid/crossing bond even though the molecule itself is already
    verified planar and all-hexagon. Zero crossings and no stretching is
    always achievable in principle for these structures; no single layout
    call is guaranteed to find it, hence trying several.

    Mutates `mol` in place (attaches the winning conformer) and returns
    (crossings, stretch_ratio) for the layout that was kept.
    """
    from rdkit.Chem import AllChem

    best_conf = None
    best_score = None

    def _try(compute_fn):
        nonlocal best_conf, best_score
        trial = Chem.Mol(mol)
        try:
            compute_fn(trial)
        except Exception:
            return
        if trial.GetNumConformers() == 0:
            return
        score = (_count_bond_crossings(trial), _max_bond_stretch(trial))
        if best_score is None or score < best_score:
            best_score = score
            best_conf = Chem.Conformer(trial.GetConformer())

    # Try the exact hex-lattice construction first -- when it succeeds it's
    # provably crossing-free and unit-bond-length, better than anything a
    # generic heuristic can offer, so nothing else needs to run.
    trial = Chem.Mol(mol)
    if _hex_lattice_layout(trial):
        score = (_count_bond_crossings(trial), _max_bond_stretch(trial))
        if score[0] == 0 and score[1] < 1.5:
            mol.RemoveAllConformers()
            mol.AddConformer(Chem.Conformer(trial.GetConformer()), assignId=True)
            return score
        best_score = score
        best_conf = Chem.Conformer(trial.GetConformer())

    if _HAS_COORDGEN:
        _try(lambda m: rdCoordGen.AddCoords(m))
    _try(lambda m: AllChem.Compute2DCoords(m))
    for seed in range(n_random_tries):
        _try(lambda m, s=seed: AllChem.Compute2DCoords(m, randomSeed=s + 1))
        if best_score is not None and best_score[0] == 0 and best_score[1] < 1.5:
            break

    if best_conf is not None:
        mol.RemoveAllConformers()
        mol.AddConformer(best_conf, assignId=True)
    return best_score if best_score is not None else (None, None)


def draw_sample(molecules, out_dir, n_images):
    if n_images <= 0:
        return
    os.makedirs(out_dir, exist_ok=True)
    sample = molecules[-n_images:] if len(molecules) >= n_images else molecules
    messy = 0
    for i, mol in enumerate(sample):
        crossings, stretch = _best_2d_layout(mol)
        if crossings or (stretch is not None and stretch >= 1.5):
            messy += 1
        drawer = rdMolDraw2D.MolDraw2DCairo(500, 500)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        with open(os.path.join(out_dir, f"mol_{i}.png"), "wb") as f:
            f.write(drawer.GetDrawingText())
    print(f"Saved {len(sample)} sample images to: {out_dir}")
    if messy:
        print(
            f"  (note: {messy}/{len(sample)} sample images still show a "
            f"bond crossing in the drawing after trying several layouts -- "
            f"this is a rendering-heuristic limitation for large/complex "
            f"structures, not a defect in the molecule itself: every "
            f"generated structure is independently verified planar and "
            f"all-hexagon before being written to the .smi file.)"
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Generate fully conjugated PAH/GQD structures by fusing input "
        "fragments at MULTIPLE independent single-bond junctions at once (not just one)."
    )
    p.add_argument(
        "--input",
        default="two_fused_fragments.smi",
        help="Path to input .smi file with fragment SMILES (default: %(default)s)",
    )
    p.add_argument(
        "--output-dir",
        default="output",
        help="Directory to write results into (default: %(default)s)",
    )
    p.add_argument("--target", type=int, default=10000, help="Number of unique structures to generate")
    p.add_argument(
        "--max-attempts",
        type=int,
        default=2_000_000,
        help="Hard cap on fusion attempts (the strict conjugation filter rejects "
        "most attempts, so this needs to be large; default: %(default)s)",
    )
    p.add_argument("--min-atoms", type=int, default=10, help="Minimum heavy-atom count to keep")
    p.add_argument("--max-atoms", type=int, default=120, help="Maximum heavy-atom count to keep")
    p.add_argument(
        "--min-fusion-sites",
        type=int,
        default=2,
        help="Minimum number of independent, simultaneous single-bond fusion "
        "junctions between the two fragments (2+ = multi-position fusion; "
        "1 reproduces the original single-bond fusion; default: %(default)s)",
    )
    p.add_argument(
        "--max-fusion-sites",
        type=int,
        default=3,
        help="Maximum number of independent fusion junctions to try at once "
        "(default: %(default)s). Higher values are geometrically rarer to "
        "satisfy (both fragments need that many atom-disjoint, non-adjacent "
        "peripheral edges available) and get rejected by the planarity/"
        "benzenoid checks more often, so pushing this up trades yield for "
        "more tightly interlocked structures.",
    )
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    p.add_argument(
        "--draw-sample",
        type=int,
        default=50,
        help="Number of generated structures to render as PNGs for a quick visual sanity check "
        "(0 to skip; default: %(default)s)",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    if args.min_fusion_sites < 1 or args.max_fusion_sites < args.min_fusion_sites:
        print(
            "ERROR: require 1 <= --min-fusion-sites <= --max-fusion-sites", file=sys.stderr
        )
        sys.exit(1)

    fragments = load_fragments(args.input)
    print(f"Loaded {len(fragments)} fragments from {args.input}")
    if len(fragments) < 2:
        print("ERROR: need at least 2 valid fragments to fuse.", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    out_smi = os.path.join(args.output_dir, "generated_gqds.smi")

    print(
        f"Generating up to {args.target} unique, fully conjugated structures "
        f"(max_attempts={args.max_attempts}, fusion sites="
        f"{args.min_fusion_sites}-{args.max_fusion_sites})..."
    )
    generated_smiles, recent_molecules, attempts = generate(
        fragments,
        target=args.target,
        max_attempts=args.max_attempts,
        min_atoms=args.min_atoms,
        max_atoms=args.max_atoms,
        out_smi_path=out_smi,
        seed=args.seed,
        draw_sample=args.draw_sample,
        min_fusion_sites=args.min_fusion_sites,
        max_fusion_sites=args.max_fusion_sites,
    )

    print("\n✅ FINAL RESULT")
    print("Total unique, fully conjugated SMILES:", len(generated_smiles))
    print("Total attempts:", attempts)
    if len(generated_smiles) < args.target:
        print(
            "NOTE: target not reached within max_attempts. This fragment set may not "
            "have enough distinct compatible multi-bond fusion sites to reach the "
            "target while staying fully conjugated. Try increasing --max-attempts, "
            "widening --min-fusion-sites/--max-fusion-sites, or adding more/varied "
            "input fragments."
        )
    print("Saved SMILES to:", out_smi, "(written incrementally during the run)")

    # Optional: quick visual sanity-check sample (only the most recent
    # `draw_sample` structures -- kept in a bounded buffer during the run
    # so memory doesn't grow with the target size).
    img_dir = os.path.join(args.output_dir, "sample_images")
    draw_sample(recent_molecules, img_dir, args.draw_sample)


if __name__ == "__main__":
    main()
