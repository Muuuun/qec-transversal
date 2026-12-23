"""The named-code registry.

``REGISTRY`` maps a short name to a :class:`NamedCode` record carrying the
published ``[[n, k, d]]`` parameters, the source reference, and a builder
returning ``(H_X, H_Z)``.  It is the input set for the census in ``docs/zoo``
and for most of the test suite; it is data, not algorithm.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from ..utils.gf2 import BinaryMatrix
from .families import (
    affine_plane_lift_seed,
    annealed_css_code,
    apm_kasai,
    bipartite_grid,
    bivariate_bicycle,
    cornucopia,
    coset_lifted_product,
    cp3_18_facets,
    cpm_pair_partition,
    cpm_pair_partition_f4,
    depth_one_universal,
    directional_code,
    doubled_color_41,
    gala_abelian,
    generalized_bicycle,
    hamming_7_4,
    helix_code,
    helper_qss_css,
    hypergraph_product,
    iceberg,
    kasai_binary_pair,
    kasai_nonbinary,
    la_cross,
    lifted_product_b1,
    lifted_product_monomial,
    metacyclic_table,
    middle_reed_muller,
    paired_symmetric_14,
    permutation_group_table,
    polynomial_minor_code,
    punctured_bivariate_bicycle,
    qt_local_code,
    quadcycle,
    quantum_reed_muller_15,
    quantum_reed_muller_31,
    quantum_tanner_lift,
    quasi_dyadic,
    self_dual_bicycle,
    semidirect_cyclic_table,
    simplicial_two_form,
    small_color_code,
    steane_code,
    subset_inclusion,
    surface_code,
    toric_code,
    trivariate_tricycle,
    two_block_group_algebra,
    weighted_shift_c3_code,
)


@dataclass(frozen=True)
class NamedCode:
    """A registry entry: a constructor plus its published parameters."""

    name: str
    family: str
    build: Callable[[], tuple[BinaryMatrix, BinaryMatrix]]
    n: int
    k: int
    d: int | None = None
    d_is_upper_bound: bool = False
    source: str = ""


def _bb(l: int, m: int, a: list, b: list) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    return lambda: bivariate_bicycle(l, m, a, b)


def _sdbb(
    monomials: list, basis_1: Sequence[int], basis_2: Sequence[int]
) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    return lambda: self_dual_bicycle(monomials, basis_1, basis_2)


def _pp4(
    lift: int, shifts: Sequence[int], d: Sequence[Sequence[int]]
) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    # arXiv:2609.35601 Sec. 3.5: E follows from D and the row shifts by
    # Eq. (32); the F_4 coefficient arrays are Eqs. (24)-(25), as omega powers.
    q = (5, 7, 4, 6, 2, 0, 3, 1)
    e = [[(-d[i][q[c]] + shifts[i] + d[0][c]) % lift for c in range(8)] for i in range(3)]
    c_x = [[0, 1, 2, 0, 1, 0, 0, 2], [1, 0, 0, 2, 0, 1, 2, 0], [2, 0, 0, 1, 0, 2, 1, 0]]
    c_z = [[0, 2, 1, 0, 2, 0, 0, 1], [1, 0, 0, 2, 0, 1, 2, 0], [2, 0, 0, 1, 0, 2, 1, 0]]
    return lambda: cpm_pair_partition_f4(lift, e, d, c_x, c_z)


def _bbga_a4_c6() -> tuple[BinaryMatrix, BinaryMatrix]:
    # arXiv:2609.36213 Eqs. (15)-(16): G = A_4 x C_6 as permutations of ten
    # points, x = (1 2 3), y = (1 2)(3 4), t = (5 6 7 8 9 10) central of order
    # six; products act from right to left.
    table, (x, y, t) = permutation_group_table([[[1, 2, 3]], [[1, 2], [3, 4]], [[5, 6, 7, 8, 9, 10]]], 10)

    def word(*letters: int) -> int:
        g = 0  # the identity
        for letter in letters:
            g = table[g][letter]
        return g

    a = [word(t, t, t, t, t), word(x, t), word(x, y, x, t, t, t, t), word(y, x, y, t, t)]
    b = [word(), word(x, y, x, x, t, t, t, t, t), word(y, x, y, t, t, t, t), word(y, x, x, t)]
    return two_block_group_algebra(table, a, b)


def _clp_a4() -> tuple[BinaryMatrix, BinaryMatrix]:
    # arXiv:2610.12782 Example III.5: G = A_4 on four points, H = <(1 2)(3 4)>
    # (not normal; N_G(H) is the Klein four-group), 2 x 2 protographs
    # A = [[e, e + (2 3 4)], [e + (1 2 4), e + (1 3 4)]] over F_2[G] and
    # B = [[e, e], [e, (1 3)(2 4)]] over F_2[N]; products act from right to left.
    table, (h, n, c234, c124, c134) = permutation_group_table(
        [[[1, 2], [3, 4]], [[1, 3], [2, 4]], [[2, 3, 4]], [[1, 2, 4]], [[1, 3, 4]]], 4
    )
    a = [[[0], [0, c234]], [[0, c124], [0, c134]]]
    b = [[[0], [0]], [[0], [n]]]
    return coset_lifted_product(table, [h], a, b)


def _lu_seed_27() -> tuple[BinaryMatrix, BinaryMatrix]:
    # The CSS code D_27 of arXiv:2612.11944 App. C, Eqs. (C14)-(C16): six
    # bottom qubits i in B_0 = {0..5}, then one top qubit t_J for every
    # J subset of B_0 with |J| = 4 (15, lexicographic) and |J| = 5 (6).  X checks
    # A_i = X_i prod_{J containing i} X_{t_J}; with H_J = Z_{t_J} prod_{i in J} Z_i
    # and J_0 = {0,1,2,3}, the twenty Z checks are H_J H_{J_0} (|J| = 4,
    # J != J_0) and H_J (|J| = 5).  n = 27, k = 1, d = 3.
    from itertools import combinations

    tops = list(combinations(range(6), 4)) + list(combinations(range(6), 5))
    col = {subset: 6 + i for i, subset in enumerate(tops)}
    h_x = np.zeros((6, 27), dtype=np.uint8)
    for i in range(6):
        h_x[i, i] = 1
        for subset in tops:
            if i in subset:
                h_x[i, col[subset]] = 1

    def h_j(subset: tuple[int, ...]) -> BinaryMatrix:
        row = np.zeros(27, dtype=np.uint8)
        row[col[subset]] = 1
        row[list(subset)] = 1
        return row

    j0 = (0, 1, 2, 3)
    z_rows = [h_j(s) ^ h_j(j0) for s in tops if len(s) == 4 and s != j0]
    z_rows += [h_j(s) for s in tops if len(s) == 5]
    return h_x, np.array(z_rows, dtype=np.uint8)


def _joined_repetition_seed() -> BinaryMatrix:
    # The [11,2,6] classical code of arXiv:2612.17243 App. A, Eq. (7): two
    # five-bit repetition codes (bits 0-4, checks 0-3; bits 5-9, checks 4-7)
    # joined by check 8 on bits 0, 5 and 10.  Full row rank 9, kernel of
    # dimension 2 and minimum weight 6.
    h = np.zeros((9, 11), dtype=np.uint8)
    for block in range(2):
        for i in range(4):
            h[4 * block + i, 5 * block + i] = h[4 * block + i, 5 * block + i + 1] = 1
    h[8, [0, 5, 10]] = 1
    return h


def _many_hypercube(*sizes: int) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    # Many-hypercube codes D_{n_1,...,n_L} of arXiv:2512.00561 Sec. II: the
    # [[4,2,2]] code D_4 and the [[6,4,2]] code D_6 concatenated level by
    # level.  D_n has the all-X and all-Z checks and the logical operators
    # Z_1 = Z1 Z2, X_1 = X2 X3, Z_2 = Z2 Z3, X_2 = X1 X2, and for n = 6 the same
    # again on qubits 4-6.  A level-l code takes n_l blocks of the level
    # below: each lower logical Z (X), multiplied over all blocks, is a new
    # Z (X) check, and multiplied over the blocks of an outer logical it is a
    # new logical.  Qubit Q_{i,j,...} sits at index i + n_1 (j + ...).
    z_sets = {4: [(0, 1), (1, 2)], 6: [(0, 1), (1, 2), (3, 4), (4, 5)]}
    x_sets = {4: [(1, 2), (0, 1)], 6: [(1, 2), (0, 1), (4, 5), (3, 4)]}

    def build() -> tuple[BinaryMatrix, BinaryMatrix]:
        h_x = h_z = np.zeros((0, 1), dtype=np.uint8)
        l_x = l_z = np.ones((1, 1), dtype=np.uint8)  # one bare qubit
        for size in sizes:
            eye = np.eye(size, dtype=np.uint8)
            ones = np.ones((1, size), dtype=np.uint8)
            pick_x = np.array([[b in s for b in range(size)] for s in x_sets[size]], dtype=np.uint8)
            pick_z = np.array([[b in s for b in range(size)] for s in z_sets[size]], dtype=np.uint8)
            h_x = np.vstack([np.kron(eye, h_x), np.kron(ones, l_x)])
            h_z = np.vstack([np.kron(eye, h_z), np.kron(ones, l_z)])
            l_x, l_z = np.kron(pick_x, l_x), np.kron(pick_z, l_z)
        return h_x, h_z

    return build


def _two_level_h2(l1: int, l2: int) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    # Binary two-level codes on H_2 x H_2 of arXiv:2612.19804 Sec. 5.5
    # (Prop. 5.11, Table 4): the Hermitian construction with q = 2 and
    # multiplier 1 on C = (F_4^8 (x) B_-) + (A (x) B), where A = C(L_1),
    # B = C(L_2), A_- = C(L_1^perp), B_- = C(L_2^perp) are evaluation codes on
    # the 8 affine points of the Hermitian curve Y^2 + Y = X^3 over F_4
    # (two points over each x).  For L_1, L_2 in {L^(5), L^(7)} the check code
    # (F_4^8 (x) B_-) + (A_- (x) B) is closed under Frobenius, so with
    # 1 -> X, w -> Z the stabilizer group is the CSS group with H_X = H_Z =
    # its binary subfield subcode, (I_8 (x) b_-) stacked on (a_- (x) b):
    # C((L^(7))^perp) = C({1}) restricts to the repetition code,
    # C((L^(5))^perp) = C({1, X, X^2}) to the even-weight code on the four
    # fibres with both points of a fibre equal, and b is the dual of b_-.
    pair = np.ones((1, 2), dtype=np.uint8)
    lower = {
        7: np.ones((1, 8), dtype=np.uint8),
        5: np.kron(np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8), pair),
    }
    upper = {
        7: np.hstack([np.ones((7, 1), dtype=np.uint8), np.eye(7, dtype=np.uint8)]),
        5: np.vstack([np.kron(np.eye(4, dtype=np.uint8), pair), np.tile(np.array([[1, 0]], dtype=np.uint8), 4)]),
    }

    def build() -> tuple[BinaryMatrix, BinaryMatrix]:
        h = np.vstack([np.kron(np.eye(8, dtype=np.uint8), lower[l2]), np.kron(lower[l1], upper[l2])])
        return h, h.copy()

    return build


def _mitten(
    orders: Sequence[int],
    inverting: Sequence[Sequence[int]],
    a0: Sequence[Sequence[int]],
    a1: Sequence[Sequence[int]],
    b0: Sequence[Sequence[int]],
    b1: Sequence[Sequence[int]],
) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    # Mitten codes (arXiv:2607.28795) as printed in arXiv:2610.28538 Table 4:
    # the lifted product over G(n, sigma) of A = [a0 a1] and B = [b0 b1] with
    # H_X = [L(A) (x) I | I (x) R(B^dagger)], H_Z = [I (x) R(B) | L(A^dagger) (x) I]
    # (its Eqs. (3) and (16)), i.e. coset_lifted_product over the trivial
    # subgroup with the 2 x 1 protograph B^dagger = [[b0*], [b1*]].  Supports
    # are exponent vectors (e_1, ..., e_p) of the normal-form words
    # r_1^{e_1} ... r_p^{e_p}; n = 5 |G|, k = |G|, weight-9 checks.
    def build() -> tuple[BinaryMatrix, BinaryMatrix]:
        table = semidirect_cyclic_table(orders, inverting)

        def index(exponents: Sequence[int]) -> int:
            g = 0
            for e, n in zip(exponents, orders):
                g = g * n + e % n
            return g

        def star(exponents: Sequence[int]) -> int:  # the antipode g -> g^-1
            return table[index(exponents)].index(0)

        a = [[[index(w) for w in a0], [index(w) for w in a1]]]
        b = [[[star(w) for w in b0]], [[star(w) for w in b1]]]
        return coset_lifted_product(table, [0], a, b)

    return build


def _clustered_cyclic(
    lift: int,
    a: Sequence[Sequence[Sequence[int]]],
    b: Sequence[Sequence[Sequence[int]]],
) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    # Lifted products of arXiv:2603.05398 over the cyclic group C_l: entries
    # are exponent tuples (u, v) for x^u + x^v, () for zero.  Its Def. 1,
    # H_X = (H_a (x) I | I (x) H_b), H_Z = (I (x) H_b^* | H_a^* (x) I), is
    # coset_lifted_product over the trivial subgroup of C_l.
    def build() -> tuple[BinaryMatrix, BinaryMatrix]:
        table = metacyclic_table(lift, 1, 1)
        as_lists = lambda seed: [[list(entry) for entry in row] for row in seed]  # noqa: E731
        return coset_lifted_product(table, [0], as_lists(a), as_lists(b))

    return build


def _sce_lp(
    order_x: int,
    order_y: int,
    twist: int,
    centre: int,
    a: Sequence[Sequence[Sequence]],
    b: Sequence[Sequence[Sequence]],
) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    # Lifted products of arXiv:2606.24808 (Supplement S7) over the metacyclic
    # group <x, y | x^a = e, y^b = x^c, y x y^-1 = x^r>: its Eq. (1)/(S4)
    # H_X = [A~ (x) I | I (x) B~^T], H_Z = [I (x) B~ | A~^T (x) I] with
    # lambda(g) e_h = e_{gh} on A and rho(g) e_h = e_{hg^-1} on B.  As
    # rho(g) = R(g)^T for the repo's R(g) e_h = e_{hg}, B~^T is R applied to
    # the transposed protograph B^T with the same group elements, so this is
    # coset_lifted_product over the trivial subgroup with a = A, b = B^T.
    # Entries are lists of words x^i y^j given as (i, j), or i for x^i;
    # n = |G| (n_A n_B + m_A m_B).
    def build() -> tuple[BinaryMatrix, BinaryMatrix]:
        table = metacyclic_table(order_x, order_y, twist, centre)

        def index(word) -> int:
            i, j = (word, 0) if isinstance(word, int) else word
            return (i % order_x) * order_y + j % order_y

        lifted_a = [[[index(w) for w in entry] for entry in row] for row in a]
        transposed_b = [[[index(w) for w in b[k][l]] for k in range(len(b))] for l in range(len(b[0]))]
        return coset_lifted_product(table, [0], lifted_a, transposed_b)

    return build


def _qt(
    degree: int,
    multiset_a: list,
    multiset_b: list,
    label_a: str,
    label_b: str,
    pi_a: Sequence[int],
    pi_b: Sequence[int],
) -> Callable[[], tuple[BinaryMatrix, BinaryMatrix]]:
    return lambda: quantum_tanner_lift(
        degree,
        multiset_a,
        multiset_b,
        qt_local_code(label_a),
        qt_local_code(label_b),
        pi_a,
        pi_b,
    )


REGISTRY: dict[str, NamedCode] = {
    code.name: code
    for code in [
        # Positive controls: codes with known nontrivial strict-transversal gates.
        NamedCode("steane", "color", steane_code, 7, 1, 3, source="self-dual doubly-even"),
        NamedCode(
            "c4-22", "small", lambda: (np.ones((1, 4), np.uint8), np.ones((1, 4), np.uint8)),
            4, 2, 2, source="[[4,2,2]] iceberg code",
        ),
        NamedCode(
            "c6-22", "small",
            lambda: (
                np.asarray([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], np.uint8),
                np.asarray([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 1, 1]], np.uint8),
            ),
            6, 2, 2, source="Albert running example",
        ),
        NamedCode(
            "cube-832", "small",
            lambda: (
                np.ones((1, 8), np.uint8),
                np.asarray(
                    [[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0],
                     [1, 1, 0, 0, 1, 1, 0, 0], [1, 0, 1, 0, 1, 0, 1, 0]],
                    np.uint8,
                ),
            ),
            8, 3, 2, source="[[8,3,2]] cube code, transversal CCZ",
        ),
        NamedCode("iceberg-8", "iceberg", lambda: iceberg(4), 8, 6, 2, source="[[2m,2m-2,2]] error-detection family"),
        NamedCode("iceberg-12", "iceberg", lambda: iceberg(6), 12, 10, 2, source="[[2m,2m-2,2]] error-detection family"),
        NamedCode("qrm15", "reed-muller", quantum_reed_muller_15, 15, 1, 3, source="arXiv:1403.2734"),
        NamedCode("qrm31", "reed-muller", quantum_reed_muller_31, 31, 1, 3, source="punctured RM(1,5); level-4 transversal gate"),
        NamedCode("tesseract", "reed-muller", lambda: middle_reed_muller(4), 16, 6, 4, source="arXiv:2608.05688"),
        NamedCode("rm64", "reed-muller", lambda: middle_reed_muller(6), 64, 20, 8, source="arXiv:2608.05688"),
        NamedCode("rm256", "reed-muller", lambda: middle_reed_muller(8), 256, 70, 16, source="arXiv:2608.05688"),
        NamedCode("grid-4x6", "grid", lambda: bipartite_grid(4, 6), 24, 8, 4, source="arXiv:2608.05688"),
        NamedCode("grid-6x8", "grid", lambda: bipartite_grid(6, 8), 48, 24, 4, source="arXiv:2608.05688"),
        # Topological negative controls.
        NamedCode("toric-4", "toric", lambda: toric_code(4), 32, 2, 4),
        NamedCode("toric-10", "toric", lambda: toric_code(10), 200, 2, 10),
        NamedCode("surface-5", "surface", lambda: surface_code(5), 41, 1, 5),
        # Bivariate bicycle codes, Bravyi et al. arXiv:2308.07915 Table 3.
        NamedCode("bb72", "bivariate-bicycle", _bb(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]), 72, 12, 6, source="arXiv:2308.07915"),
        NamedCode("bb90", "bivariate-bicycle", _bb(15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]), 90, 8, 10, source="arXiv:2308.07915"),
        NamedCode("bb108", "bivariate-bicycle", _bb(9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]), 108, 8, 10, source="arXiv:2308.07915"),
        NamedCode("gross", "bivariate-bicycle", _bb(12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]), 144, 12, 12, source="arXiv:2308.07915"),
        NamedCode("two-gross", "bivariate-bicycle", _bb(12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)]), 288, 12, 18, source="arXiv:2308.07915"),
        NamedCode("bb360", "bivariate-bicycle", _bb(30, 6, [(9, 0), (0, 1), (0, 2)], [(0, 3), (25, 0), (26, 0)]), 360, 12, 24, d_is_upper_bound=True, source="arXiv:2308.07915"),
        NamedCode("bb756", "bivariate-bicycle", _bb(21, 18, [(3, 0), (0, 10), (0, 17)], [(0, 5), (3, 0), (19, 0)]), 756, 16, 34, d_is_upper_bound=True, source="arXiv:2308.07915"),
        NamedCode("bb54", "bivariate-bicycle", _bb(3, 9, [(0, 0), (0, 2), (0, 4)], [(0, 3), (1, 0), (2, 0)]), 54, 8, 6, source="arXiv:2408.10001"),
        # Symmetric BB codes with rich fold-transversal groups.
        NamedCode("bb98-symmetric", "bivariate-bicycle", _bb(7, 7, [(1, 0), (0, 3), (0, 4)], [(0, 1), (3, 0), (4, 0)]), 98, 6, 12, source="arXiv:2407.03973"),
        NamedCode("bb162-symmetric", "bivariate-bicycle", _bb(9, 9, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]), 162, 8, 12, source="arXiv:2407.03973"),
        # Spectral (idempotent-framework) bivariate bicycle codes, arXiv:2608.27565.
        # bb42 is the paper's Ex. 96 worked code (its d_Z = 7 is stated exact);
        # bb30 is the univariate metacheck instance of Ex. 102 (l = 15, m = 1);
        # bb90-2608.27565 is the first unit-multiple variant a'_1, b'_1 of Ex. 141 --
        # a genuinely different code from bb90 with the same [[90, 8]].  The paper
        # publishes no distance for the latter two, only a preserved lower bound.
        NamedCode("bb42-2608.27565", "bivariate-bicycle", _bb(3, 7, [(1, 1), (1, 4), (2, 1), (2, 3)], [(0, 2), (2, 3), (2, 4), (2, 6)]), 42, 2, 7, source="arXiv:2608.27565 Ex. 96"),
        NamedCode("bb30-2608.27565", "bivariate-bicycle", _bb(15, 1, [(0, 0), (1, 0), (4, 0), (8, 0), (9, 0), (10, 0), (11, 0), (13, 0)], [(0, 0), (3, 0), (7, 0), (8, 0), (9, 0), (10, 0), (12, 0), (14, 0)]), 30, 22, None, source="arXiv:2608.27565 Ex. 102"),
        NamedCode("bb90-2608.27565", "bivariate-bicycle", _bb(15, 3, [(3, 0), (3, 1), (6, 0), (6, 2), (12, 0)], [(0, 1), (1, 1), (2, 1), (5, 1), (9, 1), (11, 1), (12, 1)]), 90, 8, None, source="arXiv:2608.27565 Ex. 141"),
        # Weight-8-check bivariate bicycle codes (weight-4 generator polynomials),
        # arXiv:2609.06572 Tables 1-2.  d = 8 and d = 10 are the paper's exhaustive
        # bit-mask exact distances; the [[144,6]] carries only a certified LOWER
        # bound d >= 15 (exceeding the gross code's 12), which NamedCode cannot
        # express, so its d is left unpublished here and stated in the zoo text.
        NamedCode("bb72k14-2609.06572", "bivariate-bicycle", _bb(6, 6, [(0, 0), (4, 4), (0, 5), (1, 5)], [(0, 0), (4, 1), (1, 2), (3, 2)]), 72, 14, 8, source="arXiv:2609.06572 Table 2"),
        NamedCode("bb144k16-2609.06572", "bivariate-bicycle", _bb(12, 6, [(0, 0), (11, 0), (0, 5), (9, 5)], [(3, 2), (8, 2), (4, 3), (9, 3)]), 144, 16, 10, source="arXiv:2609.06572 Table 1"),
        NamedCode("bb144k6-2609.06572", "bivariate-bicycle", _bb(8, 9, [(0, 0), (4, 2), (0, 4), (0, 7)], [(0, 0), (2, 6), (5, 7), (7, 8)]), 144, 6, None, source="arXiv:2609.06572 Table 1"),
        # Weight-five bivariate bicycle codes (one three-term and one two-term
        # polynomial), arXiv:2610.06623 Table 3: the connected presentation with
        # the catalogue's largest exact figure of merit; d = 14 is the paper's
        # MILP-exact distance.
        NamedCode("bb180-2610.06623", "bivariate-bicycle", _bb(10, 9, [(0, 0), (2, 2), (5, 1)], [(0, 0), (3, 3)]), 180, 4, 14, source="arXiv:2610.06623 Table 3"),
        # Bivariate bicycle codes with heavier checks, arXiv:2612.11714 Table 4
        # (support sets F, G on C_l x C_m, cell q = i*m + j -> x^i y^j; rows with
        # twist s = 0): the weight-14 [[360,64,30]] benchmark of its abstract
        # (W14-24a) and the worked example of its App. A.1 (W14-02, Eq. (22)).
        # Every distance in that table is exact.  The weight-8 [[120,18,12]]
        # (W8-02) rebuilds too but its census overran the sweep's per-code
        # time cap.
        NamedCode("bb360k64-2612.11714", "bivariate-bicycle", _bb(6, 30, [(0, 0), (0, 6), (0, 10), (1, 4), (2, 7), (4, 21), (5, 29)], [(0, 0), (1, 29), (2, 16), (3, 5), (3, 14), (4, 6), (5, 18)]), 360, 64, 30, source="arXiv:2612.11714 Table 4 (W14-24a)"),
        NamedCode("bb90k28-2612.11714", "bivariate-bicycle", _bb(3, 15, [(0, 0), (0, 1), (0, 6), (1, 14), (2, 0), (2, 2), (2, 4)], [(0, 0), (0, 1), (0, 7), (1, 2), (2, 7), (2, 9), (2, 13)]), 90, 28, 10, source="arXiv:2612.11714 Table 4 (W14-02), Eq. (22)"),
        # Punctured bivariate bicycle codes for static qubits, arXiv:2612.11514
        # Table 3: the weight-16 bounded-disk code at rate 3/7 that saturates
        # the puncturing cap d = w (rows i = 0..7 of 14 kept).  d = 16 exact.
        NamedCode("pbb476-2612.11514", "punctured-bivariate-bicycle", lambda: punctured_bivariate_bicycle(14, 17, [(0, 3), (1, 0), (4, 15), (6, 12), (11, 4), (11, 6), (12, 14), (13, 4)], [(1, 8), (4, 16), (6, 7), (7, 4), (9, 9), (12, 8), (13, 8), (13, 13)], range(8)), 476, 204, 16, source="arXiv:2612.11514 Table 3"),
        # Weight-8 bivariate bicycle codes from the adversarial-game optimizer of
        # arXiv:2612.12458, Table 7 (A and B with four monomials each; x the
        # l-cycle, y the m-cycle).  The table's smallest code, [[42,6,7]] at
        # kd/n = 1, and the [[60,12,7]]; both distances certified by MILP.
        NamedCode("bb42k6-2612.12458", "bivariate-bicycle", _bb(3, 7, [(0, 0), (0, 1), (1, 0), (1, 3)], [(0, 0), (0, 1), (2, 2), (2, 4)]), 42, 6, 7, source="arXiv:2612.12458 Table 7"),
        NamedCode("bb60k12-2612.12458", "bivariate-bicycle", _bb(3, 10, [(0, 0), (0, 1), (0, 3), (1, 8)], [(0, 0), (0, 4), (1, 9), (2, 1)]), 60, 12, 7, source="arXiv:2612.12458 Table 7"),
        # Odd-degree quotient of the gross code, arXiv:2612.16440 Sec. S3.2:
        # the gross code (Z12 x Z6, a = x^3+y+y^2, b = y^3+x+x^2) reduced by
        # N = <x^4 y^4> of order 3.  G/N = Z12 x Z2 with generators x and
        # y^3, and y = x^8 y^3 mod N, so a -> x^3+x^4+x^8 y, b -> x+x^2+y
        # (y now of order 2).  [[48,8,4]], d by tropidist in the paper.
        NamedCode("gq48-2612.16440", "bivariate-bicycle", _bb(12, 2, [(3, 0), (4, 0), (8, 1)], [(0, 1), (1, 0), (2, 0)]), 48, 8, 4, source="arXiv:2612.16440 Sec. S3.2"),
        # Coprime bivariate bicycle codes, Wang-Mueller arXiv:2408.10001.
        NamedCode("coprime30", "coprime-bb", _bb(3, 5, [(0, 0), (1, 1), (2, 2)], [(0, 0), (2, 2), (1, 2)]), 30, 4, 6, source="arXiv:2408.10001"),
        NamedCode("coprime42", "coprime-bb", _bb(3, 7, [(0, 0), (2, 2), (0, 3)], [(0, 0), (2, 2), (1, 3)]), 42, 6, 6, source="arXiv:2408.10001"),
        NamedCode("coprime70", "coprime-bb", _bb(5, 7, [(0, 0), (1, 1), (0, 5)], [(0, 0), (1, 1), (2, 5)]), 70, 6, 8, source="arXiv:2408.10001"),
        NamedCode("coprime126", "coprime-bb", _bb(7, 9, [(0, 0), (1, 1), (2, 4)], [(0, 0), (6, 4), (6, 5)]), 126, 12, 10, source="arXiv:2408.10001"),
        NamedCode("coprime154", "coprime-bb", _bb(7, 11, [(0, 0), (1, 1), (3, 9)], [(0, 0), (5, 8), (4, 9)]), 154, 6, 16, source="arXiv:2408.10001"),
        # Trivariate bicycle, arXiv:2406.19151 (weight-5 checks).
        NamedCode("trivariate30", "trivariate-bicycle", _bb(3, 5, [(1, 0), (1, 4)], [(1, 0), (0, 2), (2, 2)]), 30, 4, 5, source="arXiv:2406.19151"),
        # Generalized bicycle codes, Panteleev-Kalachev arXiv:1904.02703 App. B.
        NamedCode("gb48", "generalized-bicycle", lambda: generalized_bicycle(24, [0, 2, 8, 15], [0, 2, 12, 17]), 48, 6, 8, source="arXiv:1904.02703 A3"),
        NamedCode("gb46", "generalized-bicycle", lambda: generalized_bicycle(23, [0, 5, 8, 12], [0, 1, 5, 7]), 46, 2, 9, source="arXiv:1904.02703 A4"),
        NamedCode("gb126", "generalized-bicycle", lambda: generalized_bicycle(63, [0, 1, 14, 16, 22], [0, 3, 13, 20, 42]), 126, 28, 8, source="arXiv:1904.02703 A2"),
        NamedCode("gb66-2608.09115", "generalized-bicycle", lambda: generalized_bicycle(33, [1, 2, 3, 5, 10, 27, 32], [0, 1, 3, 4, 5, 7, 13, 15, 22, 24, 30, 32]), 66, 20, 7, source="arXiv:2608.09115 Table I"),
        NamedCode("gb46-2608.09115", "generalized-bicycle", lambda: generalized_bicycle(23, [0, 1, 12, 13, 17, 19], [0, 1, 4, 5, 8, 9, 12, 13]), 46, 2, 8, source="arXiv:2608.09115 Table I"),
        # Two-block codes of the arXiv:2610.13880 census ("Bicycle Race"),
        # Table 2: the two weight-nine codes it simulates under circuit noise,
        # C(a, b) over C_51 and over C_30 x C_2 (x of order 30, y of order 2).
        # Distances are exact, each with a witness in the paper's database.
        NamedCode("gb102-2610.13880", "generalized-bicycle", lambda: generalized_bicycle(51, [0, 19, 27, 35, 48], [0, 7, 9, 19]), 102, 20, 10, source="arXiv:2610.13880 Table 2"),
        NamedCode("bb120-2610.13880", "bivariate-bicycle", _bb(30, 2, [(0, 0), (6, 0), (16, 1), (23, 0), (24, 1)], [(0, 0), (2, 1), (21, 1), (29, 0)]), 120, 24, 10, source="arXiv:2610.13880 Table 2"),
        # Depth-six two-block codes of arXiv:2509.26494: weight-3 polynomials
        # whose nine products a_s b_t coincide exactly once (a "collision" of
        # even order), which the paper shows is what permits a six-layer
        # syndrome-extraction circuit (seven is proved necessary for every
        # distinct-sum weight-6 two-block code).  The [[72,8,6]] of Table 3
        # over Z_6 x Z_6 and the Table S16 [[108,12,6]] over Z_54 (schedule
        # in Table S17); the paper's [[144,16,6]] over Z_12 x Z_6 rebuilds
        # exactly but its census overran the sweep's per-code cap and is not
        # listed yet.  Same H_X = [A | B], H_Z = [B^T | A^T] convention
        # (Eq. (3)).  Distances exact (meet-in-the-middle).
        NamedCode("bb72k8-2509.26494", "bivariate-bicycle", _bb(6, 6, [(0, 0), (4, 3), (5, 3)], [(0, 0), (1, 5), (4, 3)]), 72, 8, 6, source="arXiv:2509.26494 Table 3"),
        NamedCode("gb108-2509.26494", "generalized-bicycle", lambda: generalized_bicycle(54, [0, 6, 39], [0, 39, 51]), 108, 12, 6, source="arXiv:2509.26494 Tables S16, S17"),
        # Low-connectivity generalized bicycle codes of arXiv:2508.09082, all
        # with a(x) = 1 + x and k = 2: the connectivity-four families
        # b(x) = 1 + x^d over Z_{(d^2+1)/2} ([[d^2+1,2,d]], odd d, Table I and
        # Thm. IV.2) and b(x) = 1 + x^(d+1) over Z_{d^2/2} ([[d^2,2,d]], even d,
        # Thm. V.2), at d = 7 and d = 8 (two of the distances the paper
        # simulates), and the first member of its connectivity-six family
        # b(x) = (1 + x) p(x), p = P_d(x) + x^(n/2) P_(d+1)(x) over
        # Z_{(d+1)(2d+1)} ([[2(d+1)(2d+1),2,2(d+1)]], Thm. VI.3) at d = 3.
        # Same H_X = [A | B], H_Z = [B^T | A^T] convention (Sec. II).
        # Distances are the paper's exact values.
        NamedCode("gb50-2508.09082", "generalized-bicycle", lambda: generalized_bicycle(25, [0, 1], [0, 7]), 50, 2, 7, source="arXiv:2508.09082 Table I, Thm. IV.2"),
        NamedCode("gb64-2508.09082", "generalized-bicycle", lambda: generalized_bicycle(32, [0, 1], [0, 9]), 64, 2, 8, source="arXiv:2508.09082 Table I, Thm. V.2"),
        NamedCode("gb56-2508.09082", "generalized-bicycle", lambda: generalized_bicycle(28, [0, 1], [0, 3, 14, 18]), 56, 2, 8, source="arXiv:2508.09082 Thm. VI.3"),
        # Weight-6 generalized bicycle codes of arXiv:2611.37930, Thm. 1 with
        # beta = l - 1 and m = t^2: a(z) = 1 + z^l and
        # b(z) = (1 + z^(l-1))(1 + z^(tl)) over Z_{l t^2}, a
        # [[2 l t^2, 2l, min(3l - 2, t)]] code whose k and d both grow as
        # n^(1/3).  Table I, Family II (l = t = s, [[2s^3, 2s, s]]) at s = 4
        # and Family III (l = s, t = 3s - 2, [[2s(3s-2)^2, 2s, 3s-2]]) at
        # s = 3, two of the instances Sec. IV-G names.  Same H_X = [A | B],
        # H_Z = [B^T | A^T] convention (Sec. II).  Distances exact (Thm. 1).
        NamedCode("gb128-2611.37930", "generalized-bicycle", lambda: generalized_bicycle(64, [0, 4], [0, 3, 16, 19]), 128, 8, 4, source="arXiv:2611.37930 Thm. 1, Table I (Family II)"),
        NamedCode("gb294-2611.37930", "generalized-bicycle", lambda: generalized_bicycle(147, [0, 3], [0, 2, 21, 23]), 294, 6, 7, source="arXiv:2611.37930 Thm. 1, Table I (Family III)"),
        # Multi-agent search bicycle codes, Qian-Li arXiv:2608.08996 (SI construction data).
        # Abelian coset-orbit balanced products: bb288 is the paper's [[288,16,18]] over
        # Z12 x Z48 with normal K = <y^12>, reduced (as the paper states) to its lifted
        # product over Z12 x Z12; the other two have K = {e} and are two-block codes as given.
        NamedCode("bb288-2608.08996", "bivariate-bicycle", _bb(12, 12, [(1, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0), (5, 9)]), 288, 16, 18, source="arXiv:2608.08996 Table 1"),
        NamedCode("bb234-2608.08996", "bivariate-bicycle", _bb(13, 9, [(0, 0), (0, 2), (0, 8), (4, 4), (6, 8)], [(2, 8), (5, 4), (10, 2), (11, 5), (12, 0)]), 234, 28, 18, source="arXiv:2608.08996 Table 1"),
        NamedCode("bb372-2608.08996", "bivariate-bicycle", _bb(31, 6, [(5, 1), (5, 3), (7, 2), (18, 2), (30, 2)], [(10, 1), (10, 3), (21, 5), (24, 5), (26, 5)]), 372, 44, 18, source="arXiv:2608.08996 Table 1"),
        NamedCode("wzl20-2608.10912", "subset-inclusion", lambda: subset_inclusion(6, 3, 2), 20, 8, 4, source="arXiv:2608.10912 Sec. IV"),
        NamedCode("wzl120-2608.10912", "subset-inclusion", lambda: subset_inclusion(10, 3, 2), 120, 100, 4, source="arXiv:2608.10912 Sec. IV"),
        NamedCode("doubled41-2608.11160", "doubled", doubled_color_41, 41, 1, 9, source="arXiv:2608.11160 Ex. III.5"),
        # Blind-helper QSS codes, arXiv:2609.00220 Ex. 6: the explicit
        # [[2m+1, 1]] CSS family on odd m parties.  m = 3 is the Steane code
        # (the paper says so, and the rebuild confirms it), so the registry
        # takes the next three members.  The paper publishes no distance.
        NamedCode("helper11-2609.00220", "helper-qss", lambda: helper_qss_css(5), 11, 1, None, source="arXiv:2609.00220 Ex. 6"),
        NamedCode("helper15-2609.00220", "helper-qss", lambda: helper_qss_css(7), 15, 1, None, source="arXiv:2609.00220 Ex. 6"),
        NamedCode("helper19-2609.00220", "helper-qss", lambda: helper_qss_css(9), 19, 1, None, source="arXiv:2609.00220 Ex. 6"),
        # Depth-one universal codes, arXiv:2610.06730: the [[59,1,9]] code its
        # abstract names, rebuilt from the checks its ancillary file stores under
        # the database label lift:width3-59-w8.  d as the paper states it
        # (Table 1).  Its [[37,1,7]] companion lift:ghz37 rebuilds too
        # (depth_one_universal("ghz37")) but is not registered: its strict group
        # is trivial while dim A_Z = 8 and dim A_X = 10, a combination neither
        # zoo listing renders.
        NamedCode("d1u59-2610.06730", "depth-one-universal", lambda: depth_one_universal("width3-59-w8"), 59, 1, 9, source="arXiv:2610.06730 Table 1"),
        # Self-dual bivariate bicycle codes: sparse (weight-8, doubly even) codes
        # that DO carry strict transversal H and S -- the registry's positive LDPC
        # control against reading the qLDPC census as a statement about sparsity.
        # f(x, y) per Eq. (14) on the twisted torus of Tables I-II; distances are
        # the paper's exact integer-programming values.
        NamedCode("sdbb16-2510.05211", "self-dual-bb", _sdbb([(0, 0), (1, 0), (0, 1), (0, -1)], (0, 4), (2, 2)), 16, 4, 4, source="arXiv:2510.05211 Table I"),
        NamedCode("sdbb64-2510.05211", "self-dual-bb", _sdbb([(0, 0), (1, 0), (0, 1), (0, -1)], (0, 8), (4, 4)), 64, 8, 8, source="arXiv:2510.05211 Table I, Fig. 1"),
        NamedCode("sdbb152-2510.05211", "self-dual-bb", _sdbb([(0, 0), (1, 0), (2, 1), (-1, 1)], (0, 19), (4, 6)), 152, 6, 16, source="arXiv:2510.05211 Table II"),
        NamedCode("sdbb160-2510.05211", "self-dual-bb", _sdbb([(0, 0), (1, 0), (2, 2), (-1, 1)], (0, 10), (8, 0)), 160, 8, 16, source="arXiv:2510.05211 Table II"),
        NamedCode("apm1152-2604.16209", "apm-kasai", lambda: apm_kasai(96, [(5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9)], [(61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78)]), 1152, 580, 12, d_is_upper_bound=True, source="arXiv:2604.16209 Table A1"),
        NamedCode("apm2304-2604.16209", "apm-kasai", lambda: apm_kasai(192, [(71, 127), (97, 80), (67, 117), (163, 165), (25, 60), (187, 33)], [(163, 165), (55, 183), (167, 79), (139, 41), (109, 78), (31, 27)]), 2304, 1156, 14, d_is_upper_bound=True, source="arXiv:2604.16209 Table A1"),
        NamedCode("cornucopia252-2608.02773", "cornucopia", lambda: cornucopia(7, [2, 1, 1, 1, 4, 5], [5, 3, 0, 5, 2, 3]), 252, 130, 6, source="arXiv:2608.02773 Ext. Tab. 1"),
        NamedCode("cornucopia1044-2608.02773", "cornucopia", lambda: cornucopia(29, [2, 22, 20, 22, 18, 6], [27, 11, 12, 18, 21, 26]), 1044, 526, 12, source="arXiv:2608.02773 Ext. Tab. 1"),
        NamedCode("cornucopia2844-2608.02773", "cornucopia", lambda: cornucopia(79, [6, 49, 55, 18, 40, 7], [24, 41, 78, 53, 68, 21]), 2844, 1426, 18, source="arXiv:2608.02773 Ext. Tab. 1"),
        # CPM pair-partition codes, arXiv:2609.30069 App. D.2: the one instance
        # whose exponent arrays the paper prints, (J, L, P) = (3, 8, 23).  The
        # rest of its catalogue lives in an external repository, not the paper.
        NamedCode("pp184-2609.30069", "pair-partition", lambda: cpm_pair_partition(23, [[0, 0, 0, 0, 0, 0, 0, 0], [0, 12, 8, 21, 6, 1, 19, 15], [0, 9, 18, 11, 7, 17, 10, 4]], [[0, 15, 7, 22, 7, 0, 22, 15], [0, 1, 2, 4, 0, 1, 2, 4], [0, 5, 17, 6, 6, 17, 5, 0]]), 184, 50, 10, source="arXiv:2609.30069 App. D.2"),
        # Quaternary-coefficient pair-partition codes, arXiv:2609.35601 Tables
        # 1-2: three of the seven instances printed in full (all seven
        # reproduce n, k and check rank; the [[2048,512,24]] one is left out
        # because its census analysis overruns the sweep's per-code time cap).
        # Distances exact.
        NamedCode("pp320-2609.35601", "pair-partition-f4", _pp4(20, (0, 1, 7), [[0, 6, 2, 18, 2, 0, 18, 6], [0, 1, 10, 11, 0, 1, 10, 11], [0, 2, 7, 13, 13, 7, 2, 0]]), 320, 80, 14, source="arXiv:2609.35601 Tables 1-2"),
        NamedCode("pp448-2609.35601", "pair-partition-f4", _pp4(28, (0, 4, 19), [[0, 11, 16, 27, 16, 0, 27, 11], [0, 4, 7, 21, 0, 4, 7, 21], [0, 9, 19, 13, 13, 19, 9, 0]]), 448, 112, 18, source="arXiv:2609.35601 Tables 1-2"),
        NamedCode("pp416-2609.35601", "pair-partition-f4", _pp4(26, (0, 8, 12), [[0, 2, 19, 8, 19, 0, 8, 2], [0, 8, 11, 21, 0, 8, 11, 21], [0, 19, 12, 16, 16, 12, 19, 0]]), 416, 104, 17, source="arXiv:2609.35601 Tables 1-2"),
        # Bivariate bicycle codes over group algebras, arXiv:2609.36213: the
        # nonabelian [[144,16,12]] two-block code over A_4 x C_6 (Eqs. (15)-(16);
        # distance certified by exhaustive search, Prop. 4.1) and the [[18,4,3]]
        # weighted-shift code over F_2[C_3] (Eqs. (18)-(21), Prop. 5.1).
        NamedCode("bbga144-2609.36213", "two-block-group-algebra", _bbga_a4_c6, 144, 16, 12, source="arXiv:2609.36213 Eqs. (15)-(16)"),
        NamedCode("bbga18-2609.36213", "weighted-shift-bbga", weighted_shift_c3_code, 18, 4, 3, source="arXiv:2609.36213 Eqs. (18)-(21)"),
        # Its Sec. 3.3 abelian instance on the D_3-generated C_12 x C_6 shifts
        # (x = Q, y = P): weight-12 logical witnesses only, so d is an upper bound.
        NamedCode("bb144k16-2609.36213", "bivariate-bicycle", _bb(12, 6, [(0, 4), (2, 0), (3, 0), (1, 1)], [(0, 2), (0, 3), (1, 0), (5, 5)]), 144, 16, 12, d_is_upper_bound=True, source="arXiv:2609.36213 Eq. (14)"),
        # In-place-escape targets, arXiv:2612.29389 Table 1: abelian two-block
        # group-algebra codes over C_m x C_M whose 2M logical pairs are the
        # whole-fibre X and Z operators of M patches of an [[m,1]] root code
        # per block (17-qubit colour code or 23-qubit Golay code).  The table
        # lists the seed supports as indices m j + i for x^i y^j, which is the
        # element order of semidirect_cyclic_table([M, m]).  Distances as
        # published.
        NamedCode("tbga170-2612.29389", "two-block-group-algebra", lambda: two_block_group_algebra(semidirect_cyclic_table([5, 17]), [0, 5, 17, 18, 37, 50], [1, 16, 25, 30]), 170, 10, 17, source="arXiv:2612.29389 Table 1"),
        NamedCode("tbga92-2612.29389", "two-block-group-algebra", lambda: two_block_group_algebra(semidirect_cyclic_table([2, 23]), [0, 1], [0, 3, 28, 31, 33, 40]), 92, 4, 13, source="arXiv:2612.29389 Table 1"),
        NamedCode("tbga230-2612.29389", "two-block-group-algebra", lambda: two_block_group_algebra(semidirect_cyclic_table([5, 23]), [0, 1], [0, 10, 30, 38, 48, 61, 72, 78]), 230, 10, 23, source="arXiv:2612.29389 Table 1"),
        # Lifted quantum Tanner codes, Mian et al. arXiv:2608.12509.  Only the
        # instances whose two local codes are among the three the paper prints
        # in full are rebuildable; the [8,4,4] and [7,4,3] rows are named by
        # parameters only, so their column order -- which the lift depends on --
        # is not published.  d is min(d_X, d_Z) of the paper's sQetch bounds.
        # qt504 and qt756 additionally reproduce the rank and row-weight
        # multiset of the authors' own H_X, H_Z (Zenodo 10.5281/zenodo.21904804).
        NamedCode("qt720-2608.12509", "quantum-tanner", _qt(5, [[], [[2, 4, 5, 3]], [[1, 5, 4, 3, 2]], [[1, 5, 2, 3]], [[1, 3, 4, 2]], [[1, 2, 3, 4, 5]]], [[], [[2, 4, 5, 3]], [[1, 5, 4, 3, 2]], [[1, 5, 2, 3]], [[1, 3, 4, 2]], [[1, 2, 3, 4, 5]]], "633", "633", [1, 2, 3, 4, 5, 6], [1, 2, 5, 4, 6, 3]), 720, 6, 30, d_is_upper_bound=True, source="arXiv:2608.12509 Tables 3, 10, 11"),
        NamedCode("qt504-2608.12509", "quantum-tanner", _qt(7, [[], [], [[5, 6, 7]], [[5, 6, 7]], [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [5, 7]]], [[], [[1, 3], [2, 4], [5, 6, 7]], [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [5, 7]], [[1, 4, 3, 2], [5, 6]], [[1, 2, 3, 4], [6, 7]]], "734", "633", [1, 2, 3, 4, 5, 6, 7], [1, 2, 6, 3, 4, 5]), 504, 4, 12, d_is_upper_bound=True, source="arXiv:2608.12509 Tables 1, 9, 12"),
        NamedCode("qt756-2608.12509", "quantum-tanner", _qt(7, [[], [], [[5, 6, 7]], [[5, 6, 7]], [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [5, 7]]], [[], [], [[5, 6, 7]], [[5, 6, 7]], [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [5, 7]], [[1, 4, 3, 2], [5, 6]], [[1, 2, 3, 4], [6, 7]], [[1, 2, 3, 4], [5, 7]]], "734", "953", [1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 7, 8, 9, 6]), 756, 10, 9, d_is_upper_bound=True, source="arXiv:2608.12509 Tables 1, 9, 12"),
        # GALA codes, arXiv:2608.07431.  Only the abelian-lift instances are
        # rebuilt: the paper's non-abelian rows name their S_3 / S_4 elements
        # by sigma/tau labels and word syntax whose permutation realization is
        # not printed alongside the tables.  Distances are exact -- the paper
        # certifies every one by exhaustive exclusion plus a weight-d witness.
        NamedCode("gala132-2608.07431", "gala", lambda: gala_abelian([11], 12, 5, [[[2]], [[4]], [[3]], [[6]], [[3]], [[9]]], [[[9]], [[2]], [[8]], [[5]], [[8]], [[7]]]), 132, 30, 12, source="arXiv:2608.07431 Table S5"),
        NamedCode("gala136-2608.07431", "gala", lambda: gala_abelian([17], 8, 3, [[[2]], [[1]], [[3], [16]], [[13], [12]]], [[[15]], [[4], [5]], [[14], [1]], [[16]]]), 136, 34, 12, source="arXiv:2608.07431 Table S5"),
        NamedCode("gala672-2608.07431", "gala", lambda: gala_abelian([2, 3, 14], 8, 2, [[[1, 1, 5]], [[0, 2, 7], [0, 0, 10]], [[1, 2, 5]], [[1, 0, 6], [0, 0, 8]]], [[[0, 1, 13]], [[1, 0, 10], [0, 2, 10]], [[0, 0, 6]], [[1, 0, 8], [0, 1, 12]]]), 672, 336, 12, source="arXiv:2608.07431 Table S3"),
        # Concatenated symplectic double ("Helix") codes, arXiv:2609.03194
        # App. B: the [[10,2,3]] twisted toric code concatenated along its
        # ZX-duality with a larger k = 2 inner code than the [[4,2,2]] of the
        # published [[20,2,6]] C4-Helix (arXiv:2510.18753).  Distances are the
        # paper's 3 x d_inner; the rebuilt [[20,2,6]] reproduces its Table I
        # stabilizer group exactly, which is what fixes the lift.
        NamedCode("helix60-2609.03194", "csd-helix", lambda: helix_code("carbon"), 60, 2, 12, source="arXiv:2609.03194 App. B"),
        NamedCode("helix100-2609.03194", "csd-helix", lambda: helix_code("c4-helix"), 100, 2, 18, source="arXiv:2609.03194 App. B"),
        # Hypergraph and lifted products.
        NamedCode("hgp-hamming", "hypergraph-product", lambda: hypergraph_product(hamming_7_4(), hamming_7_4()), 58, 16, 3, source="arXiv:0903.0566"),
        # Hypergraph product of the connected two-sheet lift of the AG(2,3)
        # point-line incidence matrix with itself, arXiv:2611.35502 Sec. 6.1
        # and App. E.1: an 18 x 24 seed of rank 18 whose kernel has minimum
        # weight 6, hence d = 6.  The one-sheet [[225,9,6]] product already
        # appears in earlier decoding studies (its Refs. [46, 47]).
        NamedCode("hgp900-2611.35502", "hypergraph-product", lambda: hypergraph_product(affine_plane_lift_seed(2), affine_plane_lift_seed(2)), 900, 36, 6, source="arXiv:2611.35502 Sec. 6.1, App. E.1"),
        # Hypergraph product of the joined-repetition [11,2,6] code with
        # itself, arXiv:2612.17243 App. A, Eqs. (7)-(8): n = 11^2 + 9^2,
        # k = 2^2 (the transpose code is trivial) and d = 6, the host into
        # which the paper embeds four [[13,1,3]] surface codes.
        NamedCode("hgp202-2612.17243", "hypergraph-product", lambda: hypergraph_product(_joined_repetition_seed(), _joined_repetition_seed()), 202, 4, 6, source="arXiv:2612.17243 App. A, Eqs. (7)-(8)"),
        NamedCode("lacross65", "la-cross", lambda: la_cross(7, 3), 65, 9, 4, source="arXiv:2404.13010"),
        NamedCode("lacross400", "la-cross", lambda: la_cross(16, 4), 400, 16, 8, source="arXiv:2404.13010"),
        NamedCode("lifted-b1", "lifted-product", lifted_product_b1, 882, 24, 24, d_is_upper_bound=True, source="arXiv:1904.02703 B1"),
        # Lifted-product data codes of arXiv:2609.39874 (algebraic surgery on
        # atom arrays): LP(A, A^dagger) of monomial protographs over cyclic
        # groups -- the 3 x 5 seed over C_9 of Eq. (S36) and the 2 x 4 seed over
        # C_15 of Sec. SII.1; distances as the paper states them.
        NamedCode("lp306-2609.39874", "lifted-product", lambda: lifted_product_monomial(9, [[0, 0, 0, 0, 0], [0, 5, 2, 6, 1], [0, 8, 4, 5, 2]]), 306, 52, 8, source="arXiv:2609.39874 Eq. (S36)"),
        NamedCode("lp300-2609.39874", "lifted-product", lambda: lifted_product_monomial(15, [[0, 0, 0, 0], [0, 1, 3, 7]]), 300, 66, 6, source="arXiv:2609.39874 Sec. SII.1"),
        # Clustered-cyclic codes of arXiv:2603.05398 (Def. 1; seed pairs of the
        # appendix "Representative CC codes"): lifted products over
        # F_2[x]/(x^l + 1), l odd, of square seeds H_a, H_b whose nonzero
        # entries are binomials x^u + x^v, with
        # H_X = (H_a (x) I | I (x) H_b), H_Z = (I (x) H_b^* | H_a^* (x) I);
        # n = 2 l n_a n_b, k = 2 n_a n_b, weight-8 checks.  Distances exact
        # (the paper excludes every logical operator below d).
        NamedCode("cc136-2603.05398", "lifted-product", _clustered_cyclic(17, [[(2, 15), (4, 13)], [(4, 13), (4, 8)]], [[(8, 9), (1, 16)], [(1, 16), (14, 15)]]), 136, 8, 15, source="arXiv:2603.05398 Table 1, App. 'Representative CC codes' (k = 8 seeds)"),
        NamedCode("cc198-2603.05398", "lifted-product", _clustered_cyclic(11, [[(1, 10), (5, 6), ()], [(5, 6), (), (1, 10)], [(), (1, 10), (5, 6)]], [[(2, 9), (2, 9), ()], [(2, 9), (), (4, 7)], [(), (4, 7), (3, 8)]]), 198, 18, 10, source="arXiv:2603.05398 Table 1, App. 'Representative CC codes' (k = 18 seeds)"),
        # 2-form homological code on the 18-vertex triangulation CP^3_18 of
        # complex projective 3-space (Bagchi-Datta, arXiv:1012.3235, appendix),
        # arXiv:2611.38233 Sec. V A: qubits on the 783 triangles,
        # X checks on the 153 edges, Z checks on the 2110 tetrahedra;
        # k = dim H_2(CP^3; F_2) = 1, d_Z = 4 and 91 <= d_X <= 149, so d = 4.
        NamedCode("cp783-2611.38233", "simplicial-two-form", lambda: simplicial_two_form(cp3_18_facets()), 783, 1, 4, source="arXiv:2611.38233 Sec. V A; triangulation of arXiv:1012.3235, appendix"),
        # Coset lifted product codes of arXiv:2610.12782: protographs acting on
        # the cosets G/H of a non-normal subgroup.  Only the worked A_4 example
        # is printed in group elements (the tabulated codes are words in GAP
        # SmallGroup generators); d_X = d_Z = 4 is the paper's integer-program
        # value.
        NamedCode("clp48-2610.12782", "coset-lifted-product", _clp_a4, 48, 6, 4, source="arXiv:2610.12782 Example III.5"),
        # Mitten codes of Bhardwaj et al. arXiv:2607.28795 -- rate-1/5 lifted
        # products of 1 x 2 weight-3 base matrices over non-abelian groups --
        # rebuilt from the explicit G(n, sigma) presentations of arXiv:2610.28538
        # Table 4 (the NeST architecture paper takes these three over from
        # Ref. [3]; its own four larger search results, [[480,96,<=16]] to
        # [[1400,280,<=28]], are not registered).  Distances are exact there.
        NamedCode("mitten150-2610.28538", "mitten", _mitten([3, 10], [(2, 1)], [(0, 0), (1, 7), (2, 6)], [(0, 0), (1, 5), (0, 6)], [(1, 4), (1, 6), (2, 2)], [(0, 0), (1, 9), (0, 6)]), 150, 30, 10, source="arXiv:2610.28538 Table 4"),
        NamedCode("mitten200-2610.28538", "mitten", _mitten([5, 4, 2], [(3, 1)], [(1, 2, 0), (2, 1, 1), (3, 1, 1)], [(0, 0, 0), (2, 1, 0), (2, 2, 0)], [(4, 0, 0), (4, 3, 0), (0, 1, 0)], [(0, 0, 0), (3, 0, 0), (3, 1, 1)]), 200, 40, 12, source="arXiv:2610.28538 Table 4"),
        NamedCode("mitten300-2610.28538", "mitten", _mitten([6, 10], [(2, 1)], [(2, 3), (3, 2), (4, 4)], [(0, 0), (1, 6), (3, 8)], [(1, 0), (0, 4), (0, 7)], [(0, 0), (2, 6), (5, 2)]), 300, 60, 14, source="arXiv:2610.28538 Table 4"),
        # Polynomial-minor codes of arXiv:2610.19459 (Table II): the three
        # 2 x 2 minors of a 2 x 3 circulant-polynomial matrix H_X give H_Z, so
        # n = 3N.  The smallest instance, the N = 21 instance (with the paper's
        # weight-reducing multiplier q_3) and the headline [[255,80,12]];
        # distances are the paper's exact values.
        NamedCode("pm27-2610.19459", "polynomial-minor", lambda: polynomial_minor_code(9, [0, 1, 3], [0, 1], [2, 5, 6]), 27, 4, 4, source="arXiv:2610.19459 Table II Ex. 1"),
        NamedCode("pm63-2610.19459", "polynomial-minor", lambda: polynomial_minor_code(21, [2, 4, 11, 16], [13, 17, 18], [5, 9, 10], multiplier=[0, 7, 8]), 63, 15, 6, source="arXiv:2610.19459 Table II Ex. 3"),
        NamedCode("pm255-2610.19459", "polynomial-minor", lambda: polynomial_minor_code(85, [0, 17, 24, 34, 40, 44, 45], [5, 22, 29, 39, 45, 49, 50], [1, 38, 41, 46, 55, 65, 74, 84]), 255, 80, 12, source="arXiv:2610.19459 Sec. IV-A"),
        # Trivariate tricycle codes of arXiv:2508.08191 (length-3 chain complex
        # from three trivariate polynomials): the smallest CCZ instance of Table 3
        # and two weight-9/6 codes of Table 1; d = min(d_X, d_Z) as the
        # paper states it.
        NamedCode("tt21-2508.08191", "trivariate-tricycle", lambda: trivariate_tricycle(7, 1, 1, [(0, 0, 0), (1, 0, 0)], [(0, 0, 0), (5, 0, 0)], [(0, 0, 0), (4, 0, 0)]), 21, 3, 3, source="arXiv:2508.08191 Table 3"),
        NamedCode("tt72-2508.08191", "trivariate-tricycle", lambda: trivariate_tricycle(4, 3, 2, [(0, 0, 0), (0, 1, 0), (1, 2, 0)], [(0, 0, 0), (0, 1, 1), (2, 2, 0)], [(0, 0, 0), (1, 2, 1), (2, 1, 0)]), 72, 6, 6, source="arXiv:2508.08191 Table 1"),
        NamedCode("tt180-2508.08191", "trivariate-tricycle", lambda: trivariate_tricycle(5, 4, 3, [(0, 0, 0), (2, 3, 1), (4, 1, 0)], [(0, 0, 0), (3, 0, 0), (4, 0, 2)], [(0, 0, 0), (3, 3, 0), (4, 1, 2)]), 180, 12, 8, source="arXiv:2508.08191 Table 1"),
        # Quadcycle codes of arXiv:2610.10731 (four-dimensional balanced products
        # of four group-algebra elements, the single-shot receiving codes of its
        # magic-state factories): the three smallest rows of Table 2.  d = 6 and
        # d = 8 are exact (MaxSAT); d = 14 is the paper's Stern estimate.
        NamedCode("quad54-2610.10731", "quadcycle", lambda: quadcycle((3, 3), [(0, 0), (1, 0)], [(0, 0), (0, 1)], [(1, 0), (0, 1)], [(0, 0), (1, 1)]), 54, 6, 6, source="arXiv:2610.10731 Table 2"),
        NamedCode("quad72-2610.10731", "quadcycle", lambda: quadcycle((3, 4), [(0, 0), (1, 1)], [(0, 0), (0, 1)], [(1, 0), (0, 1)], [(0, 0), (1, 0), (2, 0), (0, 2)]), 72, 6, 8, source="arXiv:2610.10731 Table 2"),
        NamedCode("quad162-2610.10731", "quadcycle", lambda: quadcycle((3, 9), [(0, 0), (0, 1)], [(1, 0), (0, 2)], [(2, 0), (0, 2)], [(0, 0), (1, 0), (0, 3), (0, 6)]), 162, 6, 14, d_is_upper_bound=True, source="arXiv:2610.10731 Table 2"),
        # Multivariate multicycle (MM) codes of arXiv:2601.18879: qubits in the
        # middle degree of the Koszul complex K(F, G, H, I) over
        # F_2[w, x, y, z]/(w^l - 1, x^m - 1, y^p - 1, z^q - 1), which is the
        # quadcycle complex up to basis order (exponent tuples are (w, x, y, z)).
        # The [[96,12,8]] of Table 5 (weight 12) and the [[144,12,12]] of
        # Table 3 (weight 9), the parameters the abstract leads with; both
        # rows carry no "<=", i.e. exact by matching bounds (App. C).
        NamedCode("mm96-2601.18879", "multivariate-multicycle", lambda: quadcycle((2, 2, 2, 2), [(1, 0, 1, 0), (1, 0, 0, 1), (1, 0, 0, 0), (0, 0, 0, 0)], [(1, 1, 0, 1), (1, 0, 1, 0), (1, 0, 0, 1), (1, 0, 0, 0)], [(1, 1, 1, 1), (1, 0, 0, 0), (0, 1, 1, 1), (0, 0, 1, 0)], [(1, 1, 1, 1), (1, 0, 0, 0), (0, 0, 1, 1), (0, 0, 0, 0)]), 96, 12, 8, source="arXiv:2601.18879 Table 5"),
        NamedCode("mm144-2601.18879", "multivariate-multicycle", lambda: quadcycle((3, 2, 2, 2), [(2, 1, 1, 0), (1, 0, 0, 0), (0, 1, 1, 1)], [(2, 1, 0, 0), (1, 1, 1, 0), (0, 0, 0, 1)], [(2, 1, 0, 1), (1, 1, 0, 0), (0, 1, 1, 1)], [(2, 0, 1, 1), (1, 1, 1, 0), (0, 1, 1, 1)]), 144, 12, 12, source="arXiv:2601.18879 Table 3"),
        # Univariate quadracycle (UQ) codes of arXiv:2612.37575: the same
        # middle-degree four-factor complex over the cyclic group algebra
        # F_2[x]/(x^l - 1), l = n/6, with Frobenius-type factors
        # (A, A^r, A^(r^2), A^(r^3)).  Two of the abstract's three high-rate
        # instances (weight 12) and the weight-9 [[210,18,15]]; polynomials
        # from the defining-polynomial table of App. C, all distances exact
        # as the paper states them.
        NamedCode("uq210k24-2612.37575", "univariate-quadracycle", lambda: quadcycle((35,), [(0,), (2,), (10,), (18,)], [(0,), (4,), (10,), (16,)], [(0,), (10,), (23,), (32,)], [(0,), (9,), (10,), (11,)]), 210, 24, 15, source="arXiv:2612.37575 App. C"),
        NamedCode("uq306-2612.37575", "univariate-quadracycle", lambda: quadcycle((51,), [(0,), (1,), (7,), (44,)], [(0,), (4,), (23,), (28,)], [(0,), (10,), (16,), (41,)], [(0,), (11,), (13,), (40,)]), 306, 54, 18, source="arXiv:2612.37575 App. C"),
        NamedCode("uq210k18-2612.37575", "univariate-quadracycle", lambda: quadcycle((35,), [(0,), (1,), (3,)], [(0,), (8,), (24,)], [(0,), (17,), (29,)], [(0,), (22,), (31,)]), 210, 18, 15, source="arXiv:2612.37575 App. C"),
        # Directional codes of arXiv:2507.19430 (Table S2): weight-(2a+b)
        # N^a E^b N^a stabilisers measured by CPSWAP (iSWAP-type) layers on the
        # nearest-neighbour square grid and wrapped around the twisted torus
        # Z^2/<v1, v2> under Layout 1.  The smallest members of the NE^3N
        # (rectangular, hex-grid capable) and N^2E^2N^2 (rotated) families;
        # distances are the paper's integer-program values.
        NamedCode("dir36-2507.19430", "directional", lambda: directional_code(1, 3, (18, 0), (0, 4)), 36, 4, 4, source="arXiv:2507.19430 Table S2"),
        NamedCode("dir32-2507.19430", "directional", lambda: directional_code(2, 2, (-8, 0), (-4, 8)), 32, 6, 4, source="arXiv:2507.19430 Table S2"),
        # The rectangular d = 4 member of the N^2E^2N^2 family (Table S2).
        NamedCode("dir48k6-2507.19430", "directional", lambda: directional_code(2, 2, (12, 0), (0, 8)), 48, 6, 4, source="arXiv:2507.19430 Table S2"),
        # Paired symmetric CSS code of arXiv:2510.05708 (Example 2): H_X = H_Z =
        # G_3 = [G_0; B] built from the [[14,2,2]] Bravyi-Haah triorthogonal
        # matrix so that a transversal CNOT between the two codes is logical;
        # d = 2 as the paper states.
        NamedCode("sym14-2510.05708", "paired-symmetric", paired_symmetric_14, 14, 2, 2, source="arXiv:2510.05708 Example 2"),
        # LLM-evolved lifted-product codes of arXiv:2606.24808 (Table 1; the
        # protographs of Supplement S7): the weight-12 figure-of-merit elite
        # codes of three rate cells, distances certified exactly by the paper's
        # irreducible-cluster enumeration.
        NamedCode("sce585-2606.24808", "sce-lifted-product", _sce_lp(13, 9, 3, 0, [[[(3, 0), (5, 1), (3, 5), (8, 5)], [(9, 0), (5, 2), (0, 3), (3, 5)]]], [[[(9, 0), (12, 2), (7, 4), (4, 5)], [(11, 1), (1, 2), (7, 5), (2, 7)]]]), 585, 121, 24, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce592-2606.24808", "sce-lifted-product", _sce_lp(37, 1, 1, 0, [[[0, 8], [1, 36], [0, 25]], [[14, 32], [10, 34], [3, 13]]], [[[0, 25, 34], [0, 10, 21], [0], [36]], [[20], [31], [26, 29, 30], [2, 10, 34]]]), 592, 83, 18, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce560-2606.24808", "sce-lifted-product", _sce_lp(14, 2, -1, 7, [[[(0, 0), (6, 1)], [(0, 0), (2, 1)], [(0, 0), (5, 1)], [(0, 0), (0, 1)]], [[(10, 0), (13, 1)], [(1, 0), (0, 1)], [(8, 0), (2, 1)], [(12, 0), (6, 1)]]], [[[(0, 0), (11, 1)], [(0, 0), (0, 1)], [(0, 0), (9, 0)], [(0, 0), (12, 1)]], [[(4, 0), (4, 1)], [(0, 0), (12, 1)], [(10, 0), (10, 1)], [(12, 0), (11, 1)]]]), 560, 130, 14, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce572k67-2606.24808", "sce-lifted-product", _sce_lp(22, 2, -1, 11, [[[(16, 0), (17, 0)], [(15, 0), (16, 0)], [(17, 0), (20, 0)]], [[(10, 0), (13, 0)], [(6, 1), (15, 1)], [(19, 1), (20, 1)]]], [[[(8, 0), (20, 1)], [(21, 0), (8, 1)], [(17, 0), (8, 1)]], [[(6, 0), (1, 1)], [(8, 0), (20, 1)], [(21, 0), (5, 1)]]]), 572, 67, 22, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce576k82-2606.24808", "sce-lifted-product", _sce_lp(18, 2, -1, 9, [[[(8, 0), (12, 0)], [(8, 1), (10, 1)], [(4, 0), (14, 0)]], [[(13, 0), (7, 1)], [(15, 0), (4, 1)], [(3, 0), (4, 1)]]], [[[(8, 0)], [(12, 0), (0, 1)], [(17, 0)], [(17, 0), (0, 1), (1, 1)]], [[(0, 1), (16, 1)], [(4, 0)], [(17, 0), (2, 1), (3, 1)], [(6, 0)]]]), 576, 82, 15, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce580k116-2606.24808", "sce-lifted-product", _sce_lp(29, 1, 1, 0, [[[15], [6], [19, 20], [1, 14]], [[0, 17], [2, 12], [1], [18]]], [[[27], [1], [17, 27], [11, 13]], [[2, 5], [3, 4], [13], [3, 22]]]), 580, 116, 12, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce572k48-2606.24808", "sce-lifted-product", _sce_lp(22, 2, -1, 11, [[[(21, 1)], [(1, 0)], [(16, 0), (18, 0), (0, 1)]], [[(11, 1)], [(4, 0), (9, 0), (16, 1)], [(9, 0)]]], [[[(18, 1)], [(18, 0)], [(20, 0), (2, 1), (15, 1)]], [[(0, 1)], [(15, 0), (18, 0), (15, 1)], [(14, 1)]]]), 572, 48, 24, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce496-2606.24808", "sce-lifted-product", _sce_lp(31, 1, 1, 0, [[[5], [6], [4, 8]], [[18, 19], [4, 9], [14]]], [[[3], [20], [1, 2], [2, 5]], [[19, 28], [0, 26], [10], [1]]]), 496, 72, 14, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce585k117-2606.24808", "sce-lifted-product", _sce_lp(13, 9, 3, 0, [[[(5, 1), (4, 4), (12, 6)], [(3, 0), (10, 2), (0, 5)]]], [[[(10, 1), (9, 5), (3, 7)], [(7, 0), (9, 3), (4, 5)]]]), 585, 117, 20, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce580k132-2606.24808", "sce-lifted-product", _sce_lp(29, 1, 1, 0, [[[1, 4], [10, 14], [10, 19], [13, 27]], [[5, 22], [19, 26], [9, 13], [8, 9]]], [[[19, 24], [5, 12], [11, 19], [11, 20]], [[2, 9], [14, 15], [10, 27], [9, 12]]]), 580, 132, 14, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce598-2606.24808", "sce-lifted-product", _sce_lp(13, 1, 1, 0, [[[0], [9, 10], [1, 3], [0], [0, 10]], [[0], [0], [0], [6, 7], [5, 11]]], [[[], [], [0], [0], [0], [0], [0, 6], [0, 10]], [[0], [0], [], [9], [6], [3, 8], [11], [4]], [[11], [8, 10], [4, 9], [3], [7], [], [], []]]), 598, 195, 7, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce550k220-2606.24808", "sce-lifted-product", _sce_lp(11, 5, 3, 0, [[[(0, 0), (1, 0)], [(0, 0), (0, 1), (4, 2)], [(0, 0), (2, 1), (9, 3)]]], [[[(0, 0), (1, 0)], [(0, 0), (0, 1), (4, 2)], [(0, 0), (9, 1), (3, 3)]]]), 550, 220, 7, source="arXiv:2606.24808 Table 1, Supplement S7"),
        NamedCode("sce585k119-2606.24808", "sce-lifted-product", _sce_lp(13, 9, 3, 0, [[[(9, 2), (9, 3), (10, 7)], [(3, 0), (3, 2), (0, 7)]]], [[[(4, 1), (7, 2), (6, 7)], [(5, 2), (9, 7), (8, 8)]]]), 585, 119, 18, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce576k150-2606.24808", "sce-lifted-product", _sce_lp(3, 16, 2, 0, [[[(1, 2), (1, 9), (2, 11)], [(2, 7), (1, 9), (0, 15)]]], [[[(0, 0), (2, 1)], [(0, 5)], [(0, 0)], [(0, 0)], [(0, 0)]], [[(2, 2)], [(1, 7), (2, 14)], [(0, 0)], [(0, 5)], [(1, 12)]]]), 576, 150, 9, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce580k180-2606.24808", "sce-lifted-product", _sce_lp(5, 4, 2, 0, [[[(0, 1), (2, 1)], [(3, 2)], [(0, 0)], [(0, 0)], [(0, 0)]], [[(0, 2)], [(0, 0), (3, 1)], [(0, 0)], [(2, 0)], [(1, 3)]]], [[[(0, 1), (2, 1)], [(3, 2)], [(0, 0)], [(0, 0)], [(0, 0)]], [[(0, 2)], [(0, 0), (3, 1)], [(0, 0)], [(2, 0)], [(1, 3)]]]), 580, 180, 7, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce550k226-2606.24808", "sce-lifted-product", _sce_lp(11, 5, 3, 0, [[[(0, 0), (1, 0)], [(0, 0), (0, 1)], [(0, 0), (5, 2)]]], [[[(0, 0), (1, 0)], [(0, 0), (0, 2)], [(0, 0), (5, 2)]]]), 550, 226, 5, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("sce476-2606.24808", "sce-lifted-product", _sce_lp(14, 2, -1, 7, [[[(0, 0)], [(5, 0), (11, 1)], [(1, 0), (3, 1)], [(9, 0), (12, 1)]]], [[[(0, 0)], [(3, 0), (8, 1)], [(7, 0), (6, 1)], [(5, 0), (0, 1)]]]), 476, 252, 3, source="arXiv:2606.24808 Table S2, Supplement S7"),
        NamedCode("qd128k24-2605.03631", "quasi-dyadic", lambda: quasi_dyadic(4, [[[(3, 0, 6, 4, 5, 2, 7, 1)[j ^ a]] for j in range(8)] for a in range(5)]), 128, 24, 8, d_is_upper_bound=True, source="arXiv:2605.03631 Table IX"),
        NamedCode("qd128k64-2605.03631", "quasi-dyadic", lambda: quasi_dyadic(5, [[[3, 11, 26], [0, 16, 27], [6, 15, 18], [14, 20, 24]]]), 128, 64, 6, d_is_upper_bound=True, source="arXiv:2605.03631 Table X"),
        # Small high-rate 2D color codes of arXiv:2611.23420 (H_X = H_Z, one X and
        # one Z check per face; supports from the paper's code repository):
        # the smallest member of the rate-1/3 [[3k, k, 3]] hexagonal family
        # and the [[20,4,4]] of the 6.6.6 [[5k, k, 4]] family, the code the
        # abstract leads with.
        NamedCode("color18-2611.23420", "color", lambda: small_color_code("18_6_3"), 18, 6, 3, source="arXiv:2611.23420 Sec. 4.1.2"),
        NamedCode("color20-2611.23420", "color", lambda: small_color_code("20_4_4"), 20, 4, 4, source="arXiv:2611.23420 Sec. 4.2.2"),
        # The [[20,4,4]] with mixed color and Pauli boundaries (Eq. (48), the
        # "pauli" code of its Table 2), H_X != H_Z.
        NamedCode("color20pauli-2611.23420", "color", lambda: small_color_code("20_4_4_pauli"), 20, 4, 4, source="arXiv:2611.23420 Eq. (48)"),
        # Codes found by adaptive simulated annealing, arXiv:2607.19574v2
        # Appendix F (printed stabilizer generators).  Two of its SWEL codes
        # (self-dual with equivalent logicals, Sec. F.2: the class with
        # transversal global H and S) -- the [[20,4,4]], which is also its
        # [[20,4,4]] CSS entry, and the [[20,6,4]] whose automorphisms its
        # Appendix H studies -- and the smallest non-self-dual CSS code of
        # Sec. F.1, the [[22,4,5]].  Distances as in its Table 1.
        NamedCode("swel20k4-2607.19574", "annealed", lambda: annealed_css_code("swel_20_4_4"), 20, 4, 4, source="arXiv:2607.19574 App. F.2"),
        NamedCode("swel20k6-2607.19574", "annealed", lambda: annealed_css_code("swel_20_6_4"), 20, 6, 4, source="arXiv:2607.19574 App. F.2"),
        NamedCode("css22k4-2607.19574", "annealed", lambda: annealed_css_code("css_22_4_5"), 22, 4, 5, source="arXiv:2607.19574 App. F.1"),
        # A distance-three CSS code that a transversal T layer maps onto a
        # stabilizer code whose local Clifford class contains no CSS code,
        # arXiv:2612.11944 App. C (Eq. (C16), Prop. C.1): D_27, the seed
        # code of its 27-qubit LU-but-not-LC pair.  d = 3 exact.
        NamedCode("lu27-2612.11944", "lu-css-seed", _lu_seed_27, 27, 1, 3, source="arXiv:2612.11944 Eq. (C16)"),
        # Many-hypercube codes, arXiv:2512.00561 Sec. II.2: concatenations of
        # the [[4,2,2]] and [[6,4,2]] error-detecting codes with the paper's
        # logical bases.  Its two mixed level-2 codes, both [[24,8,4]]: D_{6,4}
        # ([[6,4,2]] at level 1, [[4,2,2]] at level 2) and D_{4,6} (the reverse
        # order).  d = 4 as published.
        NamedCode("mhc64-2512.00561", "many-hypercube", _many_hypercube(6, 4), 24, 8, 4, source="arXiv:2512.00561 Sec. II.2"),
        NamedCode("mhc46-2512.00561", "many-hypercube", _many_hypercube(4, 6), 24, 8, 4, source="arXiv:2512.00561 Sec. II.2"),
        # Binary two-level codes on H_2 x H_2, arXiv:2612.19804 Sec. 5.5
        # (Prop. 5.11, Table 4): Hermitian construction on evaluation codes of
        # the Hermitian curve over F_4.  Two of the four members whose
        # check code is Frobenius-closed, hence self-dual CSS: (L_1, L_2) =
        # (L5, L5) and (L7, L5).  d = 4 as published.
        NamedCode("tl64k4-2612.19804", "two-level-hermitian", _two_level_h2(5, 5), 64, 4, 4, source="arXiv:2612.19804 Table 4"),
        NamedCode("tl64k12-2612.19804", "two-level-hermitian", _two_level_h2(7, 5), 64, 12, 4, source="arXiv:2612.19804 Table 4"),
        # Explicit CPM pair-partition extensions, arXiv:2611.28847 Table 1: the
        # pair partition and integer shift parameters of a published seed are
        # frozen and re-solved at a larger circulant size, with no candidate
        # search there.  Exponent arrays from the paper's code-data repository
        # (github.com/kasaikenta/apm-pp-distance-extensions).  Distances exact.
        # The [[636,218,20]] row rebuilds too but its census overruns the
        # sweep's per-code time cap; [[1270,260,>=34]] is only bounded below.
        NamedCode("pp444-2611.28847", "pair-partition", lambda: cpm_pair_partition(37, [[32, 26, 34, 36, 0, 5, 14, 22, 33, 1, 25, 21], [16, 20, 34, 9, 32, 35, 4, 17, 19, 4, 7, 4], [19, 34, 18, 11, 4, 18, 17, 8, 11, 35, 2, 14], [5, 18, 24, 27, 26, 13, 13, 5, 24, 28, 23, 3]], [[20, 25, 3, 7, 15, 31, 2, 21, 2, 9, 3, 10], [25, 31, 34, 28, 3, 8, 14, 25, 1, 4, 18, 13], [22, 35, 30, 4, 8, 20, 19, 12, 4, 10, 3, 17], [12, 14, 13, 14, 6, 19, 20, 1, 13, 15, 3, 9]]), 444, 154, 16, source="arXiv:2611.28847 Table 1"),
        NamedCode("pp730-2611.28847", "pair-partition", lambda: cpm_pair_partition(73, [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 58, 31, 43, 1, 34, 30, 63, 15, 14], [0, 30, 4, 29, 19, 60, 14, 1, 45, 57], [0, 19, 64, 61, 3, 5, 34, 62, 60, 33]], [[0, 19, 65, 0, 63, 65, 19, 63, 45, 45], [0, 0, 5, 61, 19, 19, 15, 5, 15, 61], [0, 48, 4, 47, 47, 34, 34, 48, 0, 4], [0, 46, 31, 31, 46, 60, 16, 16, 60, 0]]), 730, 152, 24, source="arXiv:2611.28847 Table 1"),
        # Kasai-style quasi-cyclic CSS codes.
        NamedCode("kasai-binary-294", "kasai", lambda: kasai_binary_pair(6, 49), 294, 100, None, source="arXiv:2501.13444"),
        NamedCode("kasai-binary-1104", "kasai", lambda: kasai_binary_pair(8, 138), 1104, 554, None, source="arXiv:2501.13444"),
        NamedCode("kasai-gf256-2352", "kasai", lambda: kasai_nonbinary(6, 49), 2352, 800, None, source="arXiv:2412.21171 (CSA labels)"),
    ]
}
