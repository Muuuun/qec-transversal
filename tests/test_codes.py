"""Constructor and registry tests against published code parameters."""

import numpy as np
import pytest

from qec_transversal import REGISTRY, CSSCode
from qec_transversal.codes import (
    bipartite_grid,
    bivariate_bicycle,
    doubled_color_41,
    generalized_bicycle,
    helix_code,
    helper_qss_css,
    hypergraph_product,
    kasai_binary_pair,
    kasai_nonbinary,
    la_cross,
    middle_reed_muller,
    quantum_reed_muller_15,
    self_dual_bicycle,
    subset_inclusion,
    surface_code,
    toric_code,
)
from qec_transversal.utils.gf2 import rank

# Instances small enough to build in the default test run; the large ones
# (bb756, lifted-b1, kasai-*) are exercised by the marked slow test below.
FAST_NAMES = [
    name
    for name, entry in REGISTRY.items()
    if entry.n <= 500
]


@pytest.mark.parametrize("name", FAST_NAMES)
def test_registry_matches_published_parameters(name: str) -> None:
    entry = REGISTRY[name]
    h_x, h_z = entry.build()
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (entry.n, entry.k)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name", [name for name in REGISTRY if name not in FAST_NAMES]
)
def test_registry_matches_published_parameters_large(name: str) -> None:
    entry = REGISTRY[name]
    h_x, h_z = entry.build()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (entry.n, entry.k)


@pytest.mark.parametrize(
    ("monomials", "basis_1", "basis_2", "expected"),
    [
        ([(0, 0), (1, 0), (0, 1), (0, -1)], (0, 4), (2, 2), (16, 4)),
        ([(0, 0), (1, 0), (0, 1), (0, -1)], (0, 8), (4, 4), (64, 8)),
        ([(0, 0), (1, 0), (2, 1), (-1, 1)], (0, 3), (5, 0), (30, 6)),
        ([(0, 0), (1, 0), (2, 1), (-1, 1)], (0, 7), (4, 3), (56, 6)),
        ([(0, 0), (1, 0), (2, 1), (-1, 1)], (0, 19), (4, 6), (152, 6)),
        ([(0, 0), (1, 0), (2, 2), (-1, 1)], (0, 10), (8, 0), (160, 8)),
    ],
)
def test_self_dual_bicycle_reproduces_liang_chen_parameters(
    monomials: list, basis_1: tuple, basis_2: tuple, expected: tuple
) -> None:
    """Tables I-II of arXiv:2510.05211, including the twisted-torus cases."""

    h_x, h_z = self_dual_bicycle(monomials, basis_1, basis_2)
    assert np.array_equal(h_x, h_z)  # self-dual: C_X = C_Z
    assert set(h_x.sum(axis=1)) == {8}  # weight-8, hence doubly even
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == expected


def test_self_dual_bicycle_is_the_registry_positive_ldpc_control() -> None:
    """These sparse codes carry a *strict* transversal gate -- the counterexample
    to reading the qLDPC census as a claim about check sparsity."""

    for name, entry in REGISTRY.items():
        if entry.family != "self-dual-bb":
            continue
        analysis = CSSCode(*entry.build()).analyze_transversal()
        assert analysis.certified, name
        assert analysis.a_z.dimension > 0 and analysis.a_x.dimension > 0, name
        structure = analysis.to_dict()["structure"]
        assert structure["self_dual"], name
        assert structure["logically_nontrivial_rank_A_Z"] > 0, name
        assert structure["logically_nontrivial_rank_A_X"] > 0, name


def test_bivariate_bicycle_gross_code_has_trivial_strict_transversal_group() -> None:
    h_x, h_z = bivariate_bicycle(12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])
    analysis = CSSCode(h_x, h_z).analyze_transversal()
    assert analysis.a_z.dimension == 0
    assert analysis.a_x.dimension == 0
    assert analysis.certified


def test_quantum_reed_muller_15_finds_transversal_s() -> None:
    analysis = CSSCode(*quantum_reed_muller_15()).analyze_transversal()
    assert analysis.a_z.dimension == 5
    assert analysis.a_x.dimension == 0
    nontrivial = [g for g in analysis.generators if not g.is_logical_identity]
    assert len(nontrivial) == 5
    shear = np.asarray([[1, 1], [0, 1]], dtype=np.uint8)
    assert all(np.array_equal(g.logical_symplectic, shear) for g in nontrivial)
    report = analysis.to_dict()
    assert report["structure"]["all_ones_in_A_Z"] is True
    assert report["structure"]["logically_trivial_dimension_A_Z"] == 4
    assert report["logical_group"]["order"] == 2


def test_grid_code_is_self_dual_with_nontrivial_diagonal_gates() -> None:
    analysis = CSSCode(*bipartite_grid(4, 6)).analyze_transversal()
    report = analysis.to_dict()
    assert report["code"] == {"n": 24, "k": 8, "rank_X": 8, "rank_Z": 8}
    assert report["structure"]["self_dual"] is True
    assert report["structure"]["all_ones_in_A_Z"] is True
    assert report["structure"]["logically_nontrivial_rank_A_Z"] >= 1


def test_toric_and_surface_codes_have_no_strict_transversal_gates() -> None:
    for h_x, h_z in [toric_code(3), surface_code(3), la_cross(7, 3)]:
        analysis = CSSCode(h_x, h_z).analyze_transversal()
        assert analysis.a_z.dimension == 0
        assert analysis.a_x.dimension == 0


def test_generalized_bicycle_dimension_formula() -> None:
    # k = 2 * deg gcd(a, b, x^l - 1); for the PK A3 code this is 6.
    h_x, h_z = generalized_bicycle(24, [0, 2, 8, 15], [0, 2, 12, 17])
    assert CSSCode(h_x, h_z).k == 6


def test_hypergraph_product_of_full_rank_seeds() -> None:
    seed = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    h_x, h_z = hypergraph_product(seed, seed)
    code = CSSCode(h_x, h_z)
    assert code.n == 3 * 3 + 2 * 2
    assert code.k == 1  # k1*k2 + k1^T*k2^T = 1*1 + 0*0


def test_kasai_binary_pair_is_orthogonal_for_any_lift() -> None:
    for width, lift in [(6, 7), (6, 49), (8, 20)]:
        h_x, h_z = kasai_binary_pair(width, lift)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert code.n == width * lift
        assert code.k == (width - 4) * lift + 2


def test_kasai_nonbinary_expansion_preserves_orthogonality() -> None:
    h_x, h_z = kasai_nonbinary(6, 7, extension=4, seed=3)
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert code.n == 4 * 6 * 7
    assert code.k == 4 * ((6 - 4) * 7 + 2)


def test_middle_reed_muller_tesseract() -> None:
    code = CSSCode(*middle_reed_muller(4))
    assert (code.n, code.k) == (16, 6)
    report = code.analyze_transversal().to_dict()
    assert report["structure"]["self_dual"] is True


def test_gf2_matmul_large_matches_integer_path() -> None:
    from qec_transversal.utils.gf2 import gf2_matmul

    rng = np.random.default_rng(11)
    left = rng.integers(0, 2, size=(700, 900), dtype=np.uint8)
    right = rng.integers(0, 2, size=(900, 800), dtype=np.uint8)
    # Accelerate's sgemm pollutes FP flags (underflow); the BLAS path must
    # stay silent even under raise-on-everything.
    with np.errstate(all="raise"):
        fast = gf2_matmul(left, right)  # large: takes the float32 BLAS path
    exact = (left.astype(np.int64) @ right.astype(np.int64)) % 2
    assert np.array_equal(fast, exact.astype(np.uint8))


def test_schreier_sims_matches_symplectic_orders_and_closure() -> None:
    from qec_transversal.logical.group import generated_group_order, schreier_sims_order
    from qec_transversal.utils.symplectic import symplectic_group_order

    def transvection(vector: np.ndarray, qubits: int) -> np.ndarray:
        size = 2 * qubits
        form = np.zeros((size, size), dtype=np.uint8)
        form[:qubits, qubits:] = np.eye(qubits, dtype=np.uint8)
        form[qubits:, :qubits] = np.eye(qubits, dtype=np.uint8)
        matrix = np.eye(size, dtype=np.uint8)
        for index in range(size):
            basis = np.zeros(size, dtype=np.uint8)
            basis[index] = 1
            coefficient = int(basis @ form @ vector) & 1
            matrix[index] = (basis ^ (coefficient * vector)) & 1
        return matrix

    for qubits in (1, 2, 3):
        size = 2 * qubits
        generators = []
        for index in range(size):
            vector = np.zeros(size, dtype=np.uint8)
            vector[index] = 1
            generators.append(transvection(vector, qubits))
        for index in range(size - 1):
            vector = np.zeros(size, dtype=np.uint8)
            vector[index] = vector[index + 1] = 1
            generators.append(transvection(vector, qubits))
        assert schreier_sims_order(generators) == symplectic_group_order(qubits)

    rng = np.random.default_rng(5)
    for _ in range(5):
        generators = []
        for _ in range(3):
            symmetric = rng.integers(0, 2, size=(2, 2), dtype=np.uint8)
            symmetric = (symmetric + symmetric.T) % 2
            generators.append(
                np.block(
                    [
                        [np.eye(2, dtype=np.uint8), symmetric],
                        [np.zeros((2, 2), dtype=np.uint8), np.eye(2, dtype=np.uint8)],
                    ]
                ).astype(np.uint8)
            )
        closure = generated_group_order(generators, cap=100_000)
        assert closure.exact
        assert schreier_sims_order(generators) == closure.order


def test_subset_inclusion_reproduces_published_qlrc_parameters() -> None:
    h_x, h_z = subset_inclusion(6, 3, 2)
    assert h_x.shape == (6, 20)
    assert (h_x == h_z).all()
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (20, 8)


def test_helper_qss_css_reproduces_the_papers_printed_generators() -> None:
    # arXiv:2609.00220 Ex. 6 prints the m = 3 and m = 5 members in full.
    steane = ["XIIXXXI", "IXIXXIX", "IIXXIXX"]
    h_x, h_z = helper_qss_css(3)
    assert (h_x == h_z).all()
    assert ["".join("X" if bit else "I" for bit in row) for row in h_x] == steane
    eleven = [
        "XIIIIXXXXXI",
        "IXIIIXXXXIX",
        "IIXIIXXXIXX",
        "IIIXIXXIXXX",
        "IIIIXXIXXXX",
    ]
    h_x, h_z = helper_qss_css(5)
    assert ["".join("X" if bit else "I" for bit in row) for row in h_x] == eleven
    for parties in (3, 5, 7, 9):
        h_x, h_z = helper_qss_css(parties)
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (2 * parties + 1, 1)
        report = code.analyze_transversal().to_dict()
        assert report["structure"]["self_dual"]
        assert report["logical_group"]["order"] == 6
        assert report["logical_group"]["is_full_logical_clifford"]
    with pytest.raises(ValueError):
        helper_qss_css(4)


def test_helix_codes_rebuild_the_published_concatenated_double_codes() -> None:
    # arXiv:2609.03194 Table I prints the [[20,2,6]] C4-Helix generators in
    # full (some lifted checks multiplied by an inner check, which leaves the
    # stabilizer group alone); the [[60,2,12]] and [[100,2,18]] members swap
    # the inner code.
    published = [
        (0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15), (16, 17, 18, 19),
        (0, 3, 6, 7, 10, 11, 12, 15), (4, 7, 8, 9, 14, 15, 16, 19),
        (1, 2, 8, 11, 12, 13, 18, 19), (2, 3, 5, 6, 13, 14, 16, 17),
        (0, 1, 4, 5, 9, 10, 17, 18),
    ]
    table = np.zeros((len(published), 20), dtype=np.uint8)
    for row, support in zip(table, published):
        row[list(support)] = 1
    h_x, h_z = helix_code("c4")
    assert (h_x == h_z).all()
    for checks in (h_x, h_z):
        assert rank(np.vstack([checks, table])) == rank(checks) == rank(table)

    for inner, (n, k) in {"c4": (20, 2), "carbon": (60, 2), "c4-helix": (100, 2)}.items():
        h_x, h_z = helix_code(inner)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
    with pytest.raises(ValueError):
        helix_code("c6")


def test_doubled_color_41_certifies_full_k1_clifford() -> None:
    h_x, h_z = doubled_color_41()
    assert (h_x == h_z).all()
    assert h_x.shape == (20, 41)
    assert not (h_x.sum(axis=1) % 4).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (41, 1)
    report = code.analyze_transversal().to_dict()
    assert report["structure"]["self_dual"]
    assert report["logical_group"]["order"] == 6
    assert report["logical_group"]["is_full_logical_clifford"]


def test_multi_agent_bicycle_codes_match_published_weight_classes() -> None:
    # arXiv:2608.08996 Table 1: overall weight w = max(stabilizer weight,
    # qubit degree); the three abelian instances have w = 7, 10, 10.
    for name, weight in [
        ("bb288-2608.08996", 7),
        ("bb234-2608.08996", 10),
        ("bb372-2608.08996", 10),
    ]:
        entry = REGISTRY[name]
        h_x, h_z = entry.build()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (entry.n, entry.k)
        stabilizer = max(int(h_x.sum(axis=1).max()), int(h_z.sum(axis=1).max()))
        degree = int((h_x.sum(axis=0) + h_z.sum(axis=0)).max())
        assert max(stabilizer, degree) == weight


def test_apm_kasai_reproduces_published_parameters() -> None:
    from qec_transversal.codes import apm_kasai

    h_x, h_z = apm_kasai(
        96,
        [(5, 41), (85, 77), (73, 66), (1, 0), (1, 72), (37, 9)],
        [(61, 15), (1, 24), (89, 62), (25, 22), (85, 93), (25, 78)],
    )
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (1152, 580)
    # Every check row sums twelve permutation-matrix rows: weight 12.
    assert set(h_x.sum(axis=1)) == {12} and set(h_z.sum(axis=1)) == {12}


def test_gala_abelian_reproduces_published_parameters() -> None:
    """arXiv:2608.07431 Tables S3/S5: two rows beyond the registry's three.

    Every abelian row of those tables must come out at its published
    ``[[n, k]]`` and at stabilizer weight 12, so the block-circulant index
    convention of Definition 11 is pinned by more than the registry entries.
    """

    from qec_transversal.codes import gala_abelian

    rows = {
        # [[136,36,8]], L = 8, J = 3 over C_17 (Table S5).
        (136, 36): ([17], 8, 3,
                    [[[7]], [[0], [5]], [[6]], [[1], [2]]],
                    [[[10]], [[16], [15]], [[11]], [[0], [12]]]),
        # [[168,42,12]], L = 8, J = 3 over C_3 x C_7 (Table S5).
        (168, 42): ([3, 7], 8, 3,
                    [[[0, 1]], [[0, 3], [0, 2]], [[2, 4], [0, 4]], [[1, 3]]],
                    [[[0, 6]], [[2, 4]], [[1, 3], [0, 3]], [[0, 4], [0, 5]]]),
    }
    for (n, k), (moduli, rungs, active, f_terms, g_terms) in rows.items():
        h_x, h_z = gala_abelian(moduli, rungs, active, f_terms, g_terms)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
        assert set(h_x.sum(axis=1)) == {12} and set(h_z.sum(axis=1)) == {12}


def test_gala_abelian_rejects_malformed_shapes() -> None:
    from qec_transversal.codes import gala_abelian

    with pytest.raises(ValueError):  # L must be even
        gala_abelian([5], 7, 2, [[[0]]] * 3, [[[0]]] * 3)
    with pytest.raises(ValueError):  # J <= L/2
        gala_abelian([5], 8, 5, [[[0]]] * 4, [[[0]]] * 4)
    with pytest.raises(ValueError):  # one exponent per cyclic factor
        gala_abelian([3, 5], 4, 1, [[[0]], [[1]]], [[[0, 0]], [[1, 1]]])


def test_cornucopia_reproduces_published_parameters() -> None:
    from qec_transversal.codes import cornucopia

    h_x, h_z = cornucopia(7, [2, 1, 1, 1, 4, 5], [5, 3, 0, 5, 2, 3])
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (252, 130)
    assert set(h_x.sum(axis=1)) == {12} and set(h_z.sum(axis=1)) == {12}
    # Each data qubit sits in exactly three X and three Z checks.
    assert set(h_x.sum(axis=0)) == {3} and set(h_z.sum(axis=0)) == {3}


def test_qt_local_codes_match_published_parameters() -> None:
    from qec_transversal.codes import qt_local_code
    from qec_transversal.utils.gf2 import rank

    for label, length, dimension in (("633", 6, 3), ("734", 7, 3), ("953", 9, 5)):
        check, generator = qt_local_code(label)
        assert check.shape[1] == length and generator.shape[1] == length
        assert rank(generator) == dimension
        assert rank(check) == length - dimension
        assert not ((generator.astype(np.int64) @ check.T.astype(np.int64)) % 2).any()


def test_quantum_tanner_lift_reproduces_worked_example() -> None:
    """Appendix A.1 of arXiv:2608.12509: the [[756,10,(<=9,<=42)]] instance."""

    from qec_transversal.codes import qt_local_code, quantum_tanner_lift

    multiset_a = [[], [], [[5, 6, 7]], [[5, 6, 7]], [[1, 4, 3, 2], [6, 7]],
                  [[1, 4, 3, 2], [6, 7]], [[1, 4, 3, 2], [5, 7]]]
    multiset_b = [[], [], [[5, 6, 7]], [[5, 6, 7]], [[1, 4, 3, 2], [6, 7]],
                  [[1, 4, 3, 2], [5, 7]], [[1, 4, 3, 2], [5, 6]],
                  [[1, 2, 3, 4], [6, 7]], [[1, 2, 3, 4], [5, 7]]]
    h_x, h_z = quantum_tanner_lift(
        7, multiset_a, multiset_b, qt_local_code("734"), qt_local_code("953"),
        [1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 7, 8, 9, 6],
    )
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (756, 10)
    # n = n_A n_B |G| with |C_3 x. C_4| = 12, and the paper's row weights.
    assert h_x.shape == (480, 756) and h_z.shape == (288, 756)
    assert h_x.sum(axis=1).max() == 20 and set(h_z.sum(axis=1)) == {20}


def test_quantum_tanner_lift_rejects_mismatched_local_length() -> None:
    from qec_transversal.codes import qt_local_code, quantum_tanner_lift

    with pytest.raises(ValueError):
        quantum_tanner_lift(
            5, [[], [[1, 2, 3, 4, 5]]], [[], [[1, 2, 3, 4, 5]]],
            qt_local_code("633"), qt_local_code("633"), [1, 2], [1, 2],
        )


def test_cpm_pair_partition_reproduces_published_parameters() -> None:
    from qec_transversal.codes import cpm_pair_partition

    # arXiv:2609.30069 App. D.2, Eqs. (76)-(77): (J, L, P) = (3, 8, 23).
    e_x = [[0, 0, 0, 0, 0, 0, 0, 0], [0, 12, 8, 21, 6, 1, 19, 15], [0, 9, 18, 11, 7, 17, 10, 4]]
    e_z = [[0, 15, 7, 22, 7, 0, 22, 15], [0, 1, 2, 4, 0, 1, 2, 4], [0, 5, 17, 6, 6, 17, 5, 0]]
    h_x, h_z = cpm_pair_partition(23, e_x, e_z)
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (184, 50)
    # The paper's check ranks (67 each) and column/row weights J = 3, L = 8.
    assert rank(h_x) == rank(h_z) == 67
    assert set(h_x.sum(axis=0)) == {3} and set(h_x.sum(axis=1)) == {8}
    # Eq. (78): check (r, s) acts on qubit s - E[r, c] of block c.
    assert h_x[23 + 5, 1 * 23 + (5 - 12) % 23] == 1
    with pytest.raises(ValueError):
        cpm_pair_partition(23, e_x, [[0, 1, 0, 0, 0, 0, 0, 0]] + e_z[1:])


def test_cpm_pair_partition_f4_reproduces_published_parameters() -> None:
    from qec_transversal.codes import cpm_pair_partition_f4

    # arXiv:2609.35601 worked example, Eqs. (22)-(25): (J, L, P) = (3, 8, 20).
    e_x = [[0, 0, 0, 0, 0, 0, 0, 0], [0, 2, 16, 12, 13, 18, 10, 9], [0, 6, 2, 13, 18, 17, 1, 5]]
    e_z = [[0, 9, 18, 17, 18, 0, 17, 9], [0, 18, 3, 5, 0, 18, 3, 5], [0, 1, 17, 13, 13, 17, 1, 0]]
    c_x = [[0, 1, 2, 0, 1, 0, 0, 2], [1, 0, 0, 2, 0, 1, 2, 0], [2, 0, 0, 1, 0, 2, 1, 0]]
    c_z = [[0, 2, 1, 0, 2, 0, 0, 1], [1, 0, 0, 2, 0, 1, 2, 0], [2, 0, 0, 1, 0, 2, 1, 0]]
    h_x, h_z = cpm_pair_partition_f4(20, e_x, e_z, c_x, c_z)
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (320, 80)
    # Sec. 3.4 / Table 2: full check rank 120, every check row of weight 10,
    # 4P columns of weight 3 and 12P of weight 4.
    assert rank(h_x) == rank(h_z) == 120
    assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {10}
    assert sorted(h_x.sum(axis=0)).count(3) == 80 and sorted(h_x.sum(axis=0)).count(4) == 240
    with pytest.raises(ValueError):
        cpm_pair_partition_f4(20, e_x, e_z, c_x, [[1] + c_z[0][1:]] + c_z[1:])


def test_two_block_group_algebra_reproduces_published_parameters() -> None:
    from qec_transversal.codes import permutation_group_table, two_block_group_algebra

    # arXiv:2609.36213 Prop. 4.1: [[144,16,12]] over A_4 x C_6 with weight-eight
    # checks, both check ranks 64, and the all-ones vector in both row spaces.
    h_x, h_z = REGISTRY["bbga144-2609.36213"].build()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (144, 16)
    assert rank(h_x) == rank(h_z) == 64
    assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {8}
    assert set(h_x.sum(axis=0)) == set(h_z.sum(axis=0)) == {4}
    ones = np.ones((1, 144), dtype=np.uint8)
    assert rank(np.vstack([h_x, ones])) == rank(np.vstack([h_z, ones])) == 64
    # Over the abelian C_6 x C_6 the construction is the ordinary BB code:
    # A = x^3 + y + y^2, B = y^3 + x + x^2 is the [[72,12,6]] of arXiv:2308.07915.
    table, (x, y) = permutation_group_table([[[1, 2, 3, 4, 5, 6]], [[7, 8, 9, 10, 11, 12]]], 12)

    def power(g: int, e: int) -> int:
        h = 0
        for _ in range(e):
            h = table[h][g]
        return h

    h_x, h_z = two_block_group_algebra(table, [power(x, 3), y, power(y, 2)], [power(y, 3), x, power(x, 2)])
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (72, 12)
    # A Latin square that is not a group table is rejected.
    with pytest.raises(ValueError):
        two_block_group_algebra([[(i - j) % 3 for j in range(3)] for i in range(3)], [1], [1])


def test_weighted_shift_c3_code_reproduces_published_parameters() -> None:
    import itertools

    from qec_transversal.codes import weighted_shift_c3_code

    # arXiv:2609.36213 Prop. 5.1: [[18,4,3]], check ranks 7, six rows of weight
    # six and three of weight eight per sector; Eq. (21) gives A and B explicitly.
    h_x, h_z = weighted_shift_c3_code()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (18, 4)
    assert rank(h_x) == rank(h_z) == 7
    assert sorted(h_x.sum(axis=1)) == sorted(h_z.sum(axis=1)) == [6] * 6 + [8] * 3
    c = (1 - np.eye(3, dtype=np.uint8)) % 2
    i, z = np.eye(3, dtype=np.uint8), np.zeros((3, 3), dtype=np.uint8)
    j = (i + c) % 2
    a = np.block([[c, z, i], [c, c, z], [z, c, c]])
    b = np.block([[z, c, j], [z, z, c], [c, z, z]])
    assert np.array_equal(h_x, np.concatenate([a, b], axis=1))
    assert np.array_equal(h_z, np.concatenate([b.T, a.T], axis=1))
    # Eq. (22): each row space has weight enumerator 1 + 19z^6 + 45z^8 + 42z^10 + 18z^12 + 3z^14.
    for h in (h_x, h_z):
        vectors = {tuple(np.bitwise_xor.reduce(h[list(rows)], axis=0)) if rows else (0,) * 18
                   for r in range(10) for rows in itertools.combinations(range(9), r)}
        enumerator = {}
        for v in vectors:
            enumerator[sum(v)] = enumerator.get(sum(v), 0) + 1
        assert enumerator == {0: 1, 6: 19, 8: 45, 10: 42, 12: 18, 14: 3}


def test_lifted_product_monomial_reproduces_published_parameters() -> None:
    from qec_transversal.codes import lifted_product_monomial

    # arXiv:2609.39874 Sec. SI.1: [[306,52]] over R_9 with both binary check
    # ranks 127 and weight-eight checks.
    h_x, h_z = REGISTRY["lp306-2609.39874"].build()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (306, 52)
    assert rank(h_x) == rank(h_z) == 127
    assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {8}
    # Sec. SII.1: the 2 x 4 seed with exponent rows (0,0,0,0), (0,1,3,7) at
    # lift 15 gives [[300,66]].
    h_x, h_z = REGISTRY["lp300-2609.39874"].build()
    assert h_x.shape == h_z.shape == (120, 300)
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (300, 66)
    # Sec. SII.1, Eq. (S56): the 3 x 5 seed over R_15 gives [[510,76]] with
    # both check ranks 217.
    h_x, h_z = lifted_product_monomial(15, [[0, 0, 0, 0, 0], [0, 8, 13, 7, 6], [0, 14, 6, 4, 13]])
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (510, 76)
    assert rank(h_x) == rank(h_z) == 217
    # A 1 x 1 protograph at lift 1 is the trivial [[2,0]] pair of checks.
    h_x, h_z = lifted_product_monomial(1, [[0]])
    assert np.array_equal(h_x, [[1, 1]]) and np.array_equal(h_z, [[1, 1]])
    with pytest.raises(ValueError):
        lifted_product_monomial(9, [[0, 1], [0]])


def test_trivariate_tricycle_reproduces_published_parameters() -> None:
    from qec_transversal.codes import trivariate_tricycle

    # arXiv:2508.08191 Table 1: [[72,6]] at (l, m, p) = (4, 3, 2) and
    # [[180,12]] at (5, 4, 3); weight-9 X checks and weight-6 Z checks.
    for name, n, k in (("tt72-2508.08191", 72, 6), ("tt180-2508.08191", 180, 12)):
        h_x, h_z = REGISTRY[name].build()
        assert h_x.shape == (n // 3, n) and h_z.shape == (n, n)
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (n, k)
        assert set(h_x.sum(axis=1)) == {9} and set(h_z.sum(axis=1)) == {6}
    # Table 3: the two-term CCZ instance [[21,3]] at (7, 1, 1), weight-6/4 checks.
    h_x, h_z = REGISTRY["tt21-2508.08191"].build()
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (21, 3)
    assert set(h_x.sum(axis=1)) == {6} and set(h_z.sum(axis=1)) == {4}
    # Table 5: [[432,12]] at (6, 6, 4); meta-checks [A^T | B^T | C^T] kill H_Z.
    a = [(0, 0, 0), (1, 1, 3), (3, 4, 2)]
    b = [(0, 0, 0), (3, 1, 2), (3, 2, 3)]
    c = [(0, 0, 0), (4, 3, 3), (5, 0, 2)]
    h_x, h_z = trivariate_tricycle(6, 6, 4, a, b, c)
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (432, 12)
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    # H_X^T is the meta-check map composed with a block relabelling: the
    # transposed blocks [A^T | B^T | C^T] annihilate H_Z from the left.
    meta = np.hstack([h_x[:, :144].T, h_x[:, 144:288].T, h_x[:, 288:].T])
    assert not ((meta.astype(np.int64) @ h_z.astype(np.int64)) % 2).any()
    # (1, 1, 1) with A = B = C = 1 is the trivial [[3,0]] triple.
    h_x, h_z = trivariate_tricycle(1, 1, 1, [(0, 0, 0)], [(0, 0, 0)], [(0, 0, 0)])
    assert np.array_equal(h_x, [[1, 1, 1]]) and CSSCode(h_x, h_z).k == 0
    with pytest.raises(ValueError):
        trivariate_tricycle(2, 2, 2, [(0, 0)], [(0, 0, 0)], [(0, 0, 0)])
    with pytest.raises(ValueError):
        trivariate_tricycle(2, 2, 2, [(0, 0, 0), (2, 0, 0)], [(0, 0, 0)], [(0, 0, 0)])


def test_depth_one_universal_reproduces_published_parameters() -> None:
    from qec_transversal.codes import depth_one_universal

    # arXiv:2610.06730 Table 1: lift:ghz37 is [[37,1,7]] and lift:width3-59-w8
    # is [[59,1,9]]; both have checks of weight at most eight.
    for label, n in (("ghz37", 37), ("width3-59-w8", 59)):
        h_x, h_z = depth_one_universal(label)
        assert h_x.shape == h_z.shape == ((n - 1) // 2, n)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (n, 1)
        assert max(h_x.sum(axis=1).max(), h_z.sum(axis=1).max()) == 8
    # App. B.1: ghz37 is the 15-qubit Reed-Muller seed tensored with a kernel
    # of four GHZ triples and ten |+> qubits, pushed through one CNOT from
    # every kernel qubit onto the seed qubit of its set.  In the ancillary
    # file's numbering each seed qubit is followed by its kernel qubits.
    seed = [0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27, 30, 32, 35]
    kernel = [q for q in range(37) if q not in seed]
    ghz = [(8, 18, 28), (9, 23, 33), (13, 19, 34), (14, 24, 29)]
    plus = [q for q in kernel if not any(q in triple for triple in ghz)]
    seed_x, seed_z = quantum_reed_muller_15()
    x = np.zeros((18, 37), dtype=np.uint8)
    z = np.zeros((18, 37), dtype=np.uint8)
    x[:4, seed], z[:10, seed] = seed_x, seed_z
    for row, triple in enumerate(ghz):
        x[4 + row, list(triple)] = 1
        z[10 + 2 * row, [triple[0], triple[2]]] = 1
        z[11 + 2 * row, [triple[1], triple[2]]] = 1
    for row, qubit in enumerate(plus):
        x[8 + row, qubit] = 1
    for control in kernel:
        target = max(s for s in seed if s < control)
        x[:, target] ^= x[:, control]
        z[:, control] ^= z[:, target]
    h_x, h_z = depth_one_universal("ghz37")
    assert rank(x) == rank(h_x) == rank(np.vstack([x, h_x])) == 18
    assert rank(z) == rank(h_z) == rank(np.vstack([z, h_z])) == 18
    with pytest.raises(ValueError):
        depth_one_universal("ghz38")


def test_cyclic_triorthogonal_reproduces_published_parameters() -> None:
    from qec_transversal.codes import cyclic_triorthogonal

    # arXiv:2610.08012 App. C: spectral supports of the qubit construction-A
    # records [[15,1,3]], [[85,1,5]], [[127,1,7]] and [[223,1,9]].
    supports = {
        15: [1, 2, 4, 8],
        85: [1, 2, 3, 4, 6, 8, 11, 12, 16, 22, 24, 32, 43, 44, 48, 64],
        127: [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 17, 18, 20, 24, 32, 33, 34, 36, 40, 48, 64,
              65, 66, 68, 72, 80, 96],
        223: [1, 2, 4, 7, 8, 14, 15, 16, 17, 28, 30, 32, 33, 34, 41, 49, 56, 60, 64, 66, 68,
              82, 98, 105, 112, 115, 119, 120, 128, 132, 136, 164, 169, 171, 196, 197, 210],
    }
    for n, support in supports.items():
        h_x, h_z = cyclic_triorthogonal(n, support)
        assert h_x.shape == (len(support), n) and h_z.shape == (n - len(support) - 1, n)
        assert rank(h_x) == len(support) and rank(h_z) == n - len(support) - 1
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, 1)

    def weight_enumerator(rows):
        rows = rows.astype(np.int64)
        coefficients = np.array(
            [[(i >> r) & 1 for r in range(rows.shape[0])] for i in range(1 << rows.shape[0])],
            dtype=np.int64,
        )
        return np.bincount(((coefficients @ rows) % 2).sum(axis=1), minlength=rows.shape[1] + 1)

    # Theorem 16: the X-check code is triply even -- every one of the 2^16
    # codewords at n = 85 has weight divisible by eight.
    h_x, _ = cyclic_triorthogonal(85, supports[85])
    assert not (np.flatnonzero(weight_enumerator(h_x)) % 8).any()
    # S = {1, 2, 4, 8} at n = 15 is the punctured Reed-Muller code: both check
    # codes share their weight enumerators with qrm15 (the [15,4,8] simplex
    # code and the [15,10,4] even-weight subcode of the Hamming code).
    h_x, h_z = cyclic_triorthogonal(15, supports[15])
    q_x, q_z = quantum_reed_muller_15()
    assert weight_enumerator(h_x).tolist() == weight_enumerator(q_x).tolist()
    assert weight_enumerator(h_z).tolist() == weight_enumerator(q_z).tolist()
    with pytest.raises(ValueError):
        cyclic_triorthogonal(15, [1, 2, 4])  # not a union of cyclotomic cosets
    with pytest.raises(ValueError):
        cyclic_triorthogonal(15, [1, 2, 4, 8, 3, 6, 12, 9])  # 3 + 4 + 8 = 15: not triply even
    with pytest.raises(ValueError):
        cyclic_triorthogonal(16, [1, 2, 4, 8])  # even length


def test_projective_ccz_48_reproduces_published_parameters() -> None:
    from qec_transversal.codes import projective_ccz_48
    from qec_transversal.utils.gf2 import nullspace

    # arXiv:2610.09341 Sec. 3: Q_48 is the FG48 check matrix of Eq. (7) with
    # the Table 2 logical rows; the paper states d_X = 16 and d_Z = 3.
    h_x, h_z = projective_ccz_48()
    assert h_x.shape == (6, 48) and h_z.shape == (39, 48)
    assert rank(h_x) == 6 and rank(h_z) == 39
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (48, 3)

    def codewords(rows):
        rows = rows.astype(np.int64)
        coefficients = np.array(
            [[(i >> r) & 1 for r in range(rows.shape[0])] for i in range(1 << rows.shape[0])],
            dtype=np.int64,
        )
        return (coefficients @ rows) % 2

    # Prop. 2.3: FG48 is two-weight and 8-divisible -- 60 words of weight 24, 3 of weight 32.
    weights = np.bincount(codewords(h_x).sum(axis=1), minlength=49)
    assert weights[24] == 60 and weights[32] == 3 and weights.sum() == 64
    # d_X = 16: C_1 = ker H_Z has 512 words and its lightest word outside C_2 = rowspan H_X
    # weighs 16.  d_Z = 3: the columns of H_X are distinct and nonzero (Lemma 2.1), and the
    # three points with u = 0 are collinear, so they support a weight-3 Z logical.
    c_1 = codewords(nullspace(h_z))
    outside = np.array([rank(np.vstack([h_x, v])) == 7 for v in c_1])
    assert c_1[outside].sum(axis=1).min() == 16
    columns = {tuple(c) for c in h_x.T}
    assert len(columns) == 48 and (0,) * 6 not in columns
    v = np.zeros(48, dtype=np.uint8)
    v[[0, 16, 32]] = 1
    assert not ((h_x.astype(np.int64) @ v) % 2).any() and rank(np.vstack([h_z, v])) == 40

    # Prop. 3.9: the flip vector gamma(u, w) = u3 + w1 Q1(u) + w2 Q2(u) has weight 22, and
    # its T/T-dagger layer has signed weight 4 x1 x2 x3 (mod 8) on every codeword of C_1:
    # exactly the 64 words of one coset of C_2 give 4, all others 0 -- logical CCZ.
    def gamma(t, w):
        u1, u2, u3, u4 = ((t >> i) & 1 for i in range(4))
        q1 = u1 + u2 + u3 + u1 * u3 + u2 * u3 + u2 * u4
        q2 = u3 + u4 + u1 * u2 + u1 * u4 + u3 * u4
        return (u3 + w[0] * q1 + w[1] * q2) % 2

    flips = np.array([gamma(t, w) for w in ((1, 0), (0, 1), (1, 1)) for t in range(16)])
    assert flips.sum() == 22
    signed = (c_1 @ (1 - 2 * flips)) % 8
    assert set(signed.tolist()) == {0, 4} and int((signed == 4).sum()) == 64


def test_quadcycle_reproduces_published_parameters() -> None:
    from qec_transversal.codes import quadcycle, trivariate_tricycle

    # arXiv:2610.10731 Table 2: [[54,6]] over Z_3 x Z_3, [[72,6]] over
    # Z_3 x Z_4 and [[162,6]] over Z_3 x Z_9; 4|G| checks of each type.
    for name, n, k, weights in (
        ("quad54-2610.10731", 54, 6, {6}),
        ("quad72-2610.10731", 72, 6, {6, 8}),
        ("quad162-2610.10731", 162, 6, {6, 8}),
    ):
        h_x, h_z = REGISTRY[name].build()
        assert h_x.shape == h_z.shape == (2 * n // 3, n)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (n, k)
        assert set(h_x.sum(axis=1)) == weights and set(h_z.sum(axis=1)) == weights
    # The [[228,6]] row over Z_2 x Z_19 and the trivariate [[420,6]] row over
    # Z_2 x Z_5 x Z_7.
    a, b, c = [(1, 0), (0, 2)], [(1, 0), (0, 3)], [(1, 0), (0, 5)]
    h_x, h_z = quadcycle((2, 19), a, b, c, [(0, 0), (1, 1), (0, 2), (0, 9)])
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (228, 6)
    a, b, c = [(0, 0, 0), (0, 1, 1)], [(1, 0, 0), (0, 0, 2)], [(1, 1, 0), (0, 0, 3)]
    d = [(0, 0, 0), (1, 1, 0), (1, 2, 0), (0, 3, 1)]
    h_x, h_z = quadcycle((2, 5, 7), a, b, c, d)
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (420, 6)
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    # Methods: the meta-checks [A^T | B^T | C^T | D^T] and [D | B | A | C]
    # annihilate H_X and H_Z from the left; the factors a, b, c alone give
    # the paired [[210,3]] tricycle code, so k_4D = 2 k_3D.
    size = 70
    block = lambda h, i, j: h[i * size : (i + 1) * size, j * size : (j + 1) * size]
    a_t, b_t, c_t, d_t = block(h_x, 2, 0), block(h_x, 2, 1), block(h_x, 0, 0), block(h_x, 0, 3)
    meta_x = np.hstack([a_t, b_t, c_t, d_t])
    meta_z = np.hstack([d_t.T, b_t.T, a_t.T, c_t.T])
    assert not ((meta_x.astype(np.int64) @ h_x.astype(np.int64)) % 2).any()
    assert not ((meta_z.astype(np.int64) @ h_z.astype(np.int64)) % 2).any()
    tricycle = CSSCode(*trivariate_tricycle(2, 5, 7, a, b, c))
    assert (tricycle.n, tricycle.k) == (210, 3)
    # One cyclic factor of order 1 with a = b = c = d = 1 is the trivial [[6,0]] code.
    h_x, h_z = quadcycle((1,), [(0,)], [(0,)], [(0,)], [(0,)])
    assert h_x.shape == (4, 6) and CSSCode(h_x, h_z).k == 0
    with pytest.raises(ValueError):
        quadcycle((2, 2), [(0,)], [(0, 0)], [(0, 0)], [(0, 0)])
    with pytest.raises(ValueError):
        quadcycle((2, 2), [(0, 0), (2, 0)], [(0, 0)], [(0, 0)], [(0, 0)])


def test_coset_lifted_product_reproduces_published_parameters() -> None:
    from qec_transversal.codes import coset_lifted_product, permutation_group_table

    # arXiv:2610.12782 Example III.5: A_4 acting on the six cosets of the
    # non-normal H = <(1 2)(3 4)>; rank H_X = rank H_Z = 21, so [[48,6]].
    h_x, h_z = REGISTRY["clp48-2610.12782"].build()
    assert h_x.shape == h_z.shape == (24, 48)
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    assert rank(h_x) == rank(h_z) == 21 and CSSCode(h_x, h_z).k == 6
    # alpha_11 = e and alpha_12 = e + (2 3 4), whose coset action is a pair of
    # 3-cycles; beta_22 = (1 3)(2 4) acts from the right as three transpositions.
    assert (h_x[:6, :6] == np.eye(6, dtype=np.uint8)).all()
    shift = (h_x[:6, 12:18] + np.eye(6, dtype=np.int64)) % 2
    assert not np.trace(shift) and (np.linalg.matrix_power(shift, 3) == np.eye(6)).all()
    swap = h_x[6:12, 30:36].astype(np.int64)
    assert not np.trace(swap) and (swap @ swap == np.eye(6)).all()
    # The Heisenberg group of order 27 with H = <x> (Sec. III-B example and the
    # appendix walk-through): (a,b,c)(a',b',c') = (a+a', b+b', c+c'+ab').
    triples = [(a, b, c) for a in range(3) for b in range(3) for c in range(3)]
    index = {g: i for i, g in enumerate(triples)}
    table = [
        [index[((g[0] + h[0]) % 3, (g[1] + h[1]) % 3, (g[2] + h[2] + g[0] * h[1]) % 3)] for h in triples]
        for g in triples
    ]
    x, y, z = index[(1, 0, 0)], index[(0, 1, 0)], index[(0, 0, 1)]
    assert table[x][y] == table[table[y][x]][z]
    h_x, h_z = coset_lifted_product(table, [x], [[[0, z], [0, y]]], [[[0, z]], [[table[z][z]]]])
    assert (h_x.shape[1], rank(h_x), rank(h_z), CSSCode(h_x, h_z).k) == (45, 17, 18, 10)
    h_x, h_z = coset_lifted_product(table, [x], [[[0, y], [x]], [[], [0, y]]], [[[0, z], [0, z]], [[0], [0]]])
    assert (h_x.shape[1], rank(h_x), rank(h_z), CSSCode(h_x, h_z).k) == (72, 31, 31, 10)
    # H = {e} with 1 x 1 protographs over a cyclic group is a generalized
    # bicycle code: the [[102,20]] and its C_30 x C_2 companion of
    # arXiv:2610.13880 Table 2, both with weight-9 checks.
    cyclic = [[(g + h) % 51 for h in range(51)] for g in range(51)]
    h_x, h_z = coset_lifted_product(cyclic, [], [[[0, 19, 27, 35, 48]]], [[[0, 7, 9, 19]]])
    assert (h_x.shape[1], CSSCode(h_x, h_z).k) == (102, 20)
    for name, n, k in (("gb102-2610.13880", 102, 20), ("bb120-2610.13880", 120, 24)):
        h_x, h_z = REGISTRY[name].build()
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (n, k)
        assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {9}
    # (2 3 4) does not normalize H, so it cannot enter the right protograph.
    a4, (h, c234) = permutation_group_table([[[1, 2], [3, 4]], [[2, 3, 4]]], 4)
    with pytest.raises(ValueError):
        coset_lifted_product(a4, [h], [[[0]]], [[[c234]]])
    with pytest.raises(ValueError):
        coset_lifted_product(a4, [h], [[[0], [0]], [[0]]], [[[0]]])


def test_polynomial_minor_code_reproduces_published_parameters() -> None:
    from qec_transversal.codes import polynomial_minor_code

    # arXiv:2610.19459 Table II: all thirteen rows reproduce Table I's [[n, K]].
    table = [
        (9, 0, [0, 1, 3], [0, 1], [2, 5, 6], [0], 27, 4),
        (15, 0, [0, 3, 14], [6, 7, 11, 14], [4, 11, 13], [0], 45, 16),
        (21, 0, [2, 4, 11, 16], [13, 17, 18], [5, 9, 10], [0, 7, 8], 63, 15),
        (31, 0, [6, 15, 24, 27], [12, 21, 28], [4, 17, 18], [0, 2, 4, 5, 8, 12, 13, 19, 20], 93, 15),
        (31, 0, [8, 15, 30], [19, 21, 24], [25, 27, 30], [0], 93, 17),
        (45, 0, [3, 5, 26], [0, 7, 9], [17, 39, 41], [0], 135, 14),
        (45, 0, [27, 28, 31], [22, 30, 39], [12, 22, 32], [0], 135, 22),
        (45, 42, [14, 15, 33], [0, 2, 23], [7, 14, 31], [0], 135, 14),
        (45, 1, [20, 29, 42], [0, 33, 44], [0, 6, 43], [0], 135, 14),
        (45, 0, [3, 4, 6, 10, 12, 13, 15, 17, 18, 19, 20, 23, 27], [4, 5, 8, 13, 14, 17, 29, 30, 32, 35, 39],
         [9, 10, 12, 13, 14, 15, 16, 20, 21, 26, 30], [4, 5, 6, 10, 11, 12, 16, 18, 19, 20, 21, 25, 26, 27, 29, 32], 135, 32),
        (51, 0, [3, 7, 20, 24, 37, 41], [10, 17, 20, 27, 38, 50], [16, 18, 27, 30, 42, 50],
         [3, 7, 8, 11, 14, 16, 18, 20, 21, 22, 27, 29], 153, 51),
        (63, 0, [5, 17, 30, 34, 35, 42], [15, 17, 23, 47, 57], [4, 9, 51, 52, 55], [0], 189, 58),
        (85, 0, [0, 17, 24, 34, 40, 44, 45], [5, 22, 29, 39, 45, 49, 50], [1, 38, 41, 46, 55, 65, 74, 84], [0], 255, 80),
    ]
    for size, t, a, b, c, q, n, k in table:
        h_x, h_z = polynomial_minor_code(size, a, b, c, shift=t, multiplier=q)
        assert h_x.shape == (2 * size, 3 * size) and h_z.shape == (size, 3 * size)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (n, k)
        if q != [0]:  # Prop. 7: the multiplier preserves the Z stabilizer group
            _, plain = polynomial_minor_code(size, a, b, c, shift=t)
            assert rank(np.vstack([h_z, plain])) == rank(h_z) == rank(plain)
    # Sec. IV-A, the [[255,80,12]]: binary ranks 118 and 57, row weights 22
    # and 61, the weight-12 X logical of Eq. (24) and the all-ones vector in
    # Im H_Z.
    h_x, h_z = REGISTRY["pm255-2610.19459"].build()
    assert (rank(h_x), rank(h_z)) == (118, 57)
    assert set(h_x.sum(axis=1)) == {22} and set(h_z.sum(axis=1)) == {61}
    logical = np.zeros(255, dtype=np.uint8)
    logical[[0, 14, 39, 40, 45, 51, 54, 62]] = 1
    logical[[170 + e for e in (16, 25, 29, 60)]] = 1
    assert not ((h_z.astype(np.int64) @ logical) % 2).any()
    assert rank(np.vstack([h_x, logical[None, :]])) == 119
    assert rank(np.vstack([h_z, np.ones((1, 255), dtype=np.uint8)])) == 57
    # Sec. IV-B, the [[189,58,10]]: ranks 88 and 43, row weights 16 and 63.
    h_x, h_z = polynomial_minor_code(63, [5, 17, 30, 34, 35, 42], [15, 17, 23, 47, 57], [4, 9, 51, 52, 55])
    assert (rank(h_x), rank(h_z)) == (88, 43)
    assert set(h_x.sum(axis=1)) == {16} and set(h_z.sum(axis=1)) == {63}
    with pytest.raises(ValueError):
        polynomial_minor_code(9, [0], [0], [0], multiplier=[])


def test_stitched_surface_code_reproduces_published_parameters() -> None:
    from qec_transversal.codes import rotated_surface_code, stitched_surface_code
    from qec_transversal.utils.gf2 import nullspace

    # arXiv:2610.21357 Sec. II.1: rotated [[t^2, 1, t]] patches with weight-four
    # bulk and weight-two boundary checks; a column is an X logical and a row a
    # Z logical, each of weight t.
    for t in (2, 3, 4, 5):
        h_x, h_z = rotated_surface_code(t)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert h_x.shape[0] + h_z.shape[0] == rank(h_x) + rank(h_z) == t * t - 1
        assert set(h_x.sum(axis=1)) | set(h_z.sum(axis=1)) <= {2, 4}
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (t * t, 1)
        column = np.zeros(t * t, dtype=np.uint8)
        column[::t] = 1
        row = np.zeros(t * t, dtype=np.uint8)
        row[:t] = 1
        assert not ((h_z.astype(np.int64) @ column) % 2).any()
        assert rank(np.vstack([h_x, column[None, :]])) == rank(h_x) + 1
        assert not ((h_x.astype(np.int64) @ row) % 2).any()
        assert rank(np.vstack([h_z, row[None, :]])) == rank(h_z) + 1
    # Sec. II.3: under the [[4,2,2]] outer code the concatenation is
    # [[4t^2, 2, 2t]]; the lifted outer generators have weight 4t and
    # X-bar(1) X-bar(2) is a weight-2t logical, so d <= 2t.
    for t in (2, 3, 4):
        h_x, h_z = stitched_surface_code(t)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (4 * t * t, 2)
        assert h_x[-1].sum() == h_z[-1].sum() == 4 * t
        logical = np.zeros(4 * t * t, dtype=np.uint8)
        logical[0 : 2 * t * t : t] = 1
        assert logical.sum() == 2 * t
        assert not ((h_z.astype(np.int64) @ logical) % 2).any()
        assert rank(np.vstack([h_x, logical[None, :]])) == rank(h_x) + 1
    # t = 2: exhaustive distance 4 -- every kernel vector of weight below 4 is
    # a stabilizer, on both sides.
    h_x, h_z = stitched_surface_code(2)
    for checks, duals in [(h_x, h_z), (h_z, h_x)]:
        kernel = nullspace(duals)
        for bits in range(1, 2 ** kernel.shape[0]):
            chosen = [i for i in range(kernel.shape[0]) if bits >> i & 1]
            vector = np.bitwise_xor.reduce(kernel[chosen], axis=0)
            if vector.sum() < 4:
                assert rank(np.vstack([checks, vector[None, :]])) == rank(checks)
    with pytest.raises(ValueError):
        rotated_surface_code(1)


def test_mitten_codes_reproduce_published_parameters() -> None:
    from qec_transversal.codes import semidirect_cyclic_table

    # arXiv:2610.28538 Table 4 (the flagship mitten codes of arXiv:2607.28795):
    # [[150,30,10]] over C_3 x| C_10, [[200,40,12]] over C_5 x C_4 x| C_2 and
    # [[300,60,14]] over C_6 x| C_10 -- five blocks of |G| qubits, k = |G|,
    # two check blocks per sector of weight 9 and full rank.
    for name, n in (("mitten150-2610.28538", 150), ("mitten200-2610.28538", 200), ("mitten300-2610.28538", 300)):
        h_x, h_z = REGISTRY[name].build()
        assert h_x.shape == h_z.shape == (2 * n // 5, n)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, n // 5)
        assert rank(h_x) == rank(h_z) == 2 * n // 5
        assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {9}
    # Eq. (14): C_3 x| C_2 with inversion is S_3 (element orders 1, 2, 2, 2, 3, 3)
    # and C_3 x C_2 without it is the abelian C_6; identity at index 0.
    s3 = np.array(semidirect_cyclic_table([3, 2], [(2, 1)]))
    assert s3.shape == (6, 6) and not np.array_equal(s3, s3.T)
    orders = []
    for g in range(6):
        power, count = g, 1
        while power != 0:
            power, count = s3[power, g], count + 1
        orders.append(count)
    assert sorted(orders) == [1, 2, 2, 2, 3, 3]
    c6 = np.array(semidirect_cyclic_table([3, 2]))
    assert np.array_equal(c6, c6.T) and c6[0].tolist() == list(range(6))
    # r = index 2 (radix n_2 = 2) and s = index 1: s r s^-1 = r^-1 = r^2 in S_3.
    assert s3[s3[1, 2], 1] == 4
    with pytest.raises(ValueError):
        semidirect_cyclic_table([4, 3], [(2, 1)])
    with pytest.raises(ValueError):
        semidirect_cyclic_table([3, 2], [(1, 2)])


def test_directional_code_reproduces_published_parameters() -> None:
    from qec_transversal.codes import directional_code

    # arXiv:2507.19430 Table S2: every benchmarked N^a E^b N^a code with the
    # torus vectors as printed; n = |det| / 2, k as published, n/2 checks of
    # each type, all of weight 2a + b.
    table = [
        (1, 3, (18, 0), (0, 4), 36, 4), (1, 3, (18, 0), (0, 8), 72, 4), (1, 3, (36, 0), (0, 8), 144, 4),
        (2, 2, (-8, 0), (-4, 8), 32, 6), (2, 2, (12, 0), (0, 8), 48, 6), (2, 2, (12, 0), (0, 16), 96, 6),
        (2, 2, (-16, 0), (-8, 16), 128, 6), (2, 2, (24, 0), (0, 16), 192, 6),
        (2, 3, (12, 0), (6, 8), 48, 12), (2, 3, (18, 0), (0, 8), 72, 12), (2, 3, (18, 0), (0, 16), 144, 12),
        (2, 3, (24, 0), (12, 16), 192, 12), (2, 3, (36, 0), (0, 16), 288, 12),
        (2, 4, (-8, 8), (8, 8), 64, 18), (2, 4, (24, 0), (0, 16), 192, 18), (2, 4, (-16, 16), (16, 16), 256, 18),
    ]
    for alpha, beta, v1, v2, n, k in table:
        h_x, h_z = directional_code(alpha, beta, v1, v2)
        assert h_x.shape == h_z.shape == (n // 2, n)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (n, k)
        assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {2 * alpha + beta}
    for name, alpha, beta, v1, v2 in (
        ("dir36-2507.19430", 1, 3, (18, 0), (0, 4)),
        ("dir32-2507.19430", 2, 2, (-8, 0), (-4, 8)),
    ):
        h_x, h_z = REGISTRY[name].build()
        assert (h_x == directional_code(alpha, beta, v1, v2)[0]).all()
    # The paper's Fig. S3 worked example, an NE^3N code on P((12,4), (-6,8))
    # with four logical qubits; and (a, b) = (1, 2) on the (2d, 2d) torus is
    # the unrotated toric code [[2d^2, 2, d]] (Sec. 2).
    h_x, h_z = directional_code(1, 3, (12, 4), (-6, 8))
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (60, 4)
    h_x, h_z = directional_code(1, 2, (6, 0), (0, 6))
    assert (CSSCode(h_x, h_z).n, CSSCode(h_x, h_z).k) == (18, 2)
    assert set(h_x.sum(axis=1)) == {4}
    with pytest.raises(ValueError):
        directional_code(1, 2, (3, 0), (0, 4))
    with pytest.raises(ValueError):
        directional_code(0, 2, (4, 0), (0, 4))


def test_paired_symmetric_14_reproduces_published_parameters() -> None:
    from qec_transversal.codes import paired_symmetric_14

    # arXiv:2510.05708 Example 2: H_X = H_Z = G_3 = [G_0; B], a [[14,2,2]]
    # symmetric CSS code.
    h_x, h_z = paired_symmetric_14()
    assert h_x.shape == (6, 14) and (h_x == h_z).all()
    assert not ((h_x.astype(np.int64) @ h_x.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (14, 2)
    assert (h_x == REGISTRY["sym14-2510.05708"].build()[0]).all()
    # Lemma 3: G_0 (the three even rows of the [[14,2,2]] triorthogonal matrix
    # G = [G_1; G_0]) is orthogonal to B, and G_1 stays orthogonal to G_0, so
    # the transversal CNOT condition C_2^perp subset C^perp holds.
    g_1 = np.array(
        [[0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1]], np.uint8
    )
    g_0, b = h_x[:3], h_x[3:]
    assert not ((g_0.astype(np.int64) @ b.T.astype(np.int64)) % 2).any()
    assert not ((g_1.astype(np.int64) @ g_0.T.astype(np.int64)) % 2).any()
    # d = 2: Z_4 Z_8 (1-indexed) commutes with every check and is not a stabilizer.
    v = np.zeros(14, np.uint8)
    v[[3, 7]] = 1
    assert not ((h_x.astype(np.int64) @ v) % 2).any()
    assert rank(np.vstack([h_x, v])) == 7


def test_sce_lifted_products_reproduce_published_parameters() -> None:
    from qec_transversal.codes import metacyclic_table

    # arXiv:2606.24808 Table 1 / Supplement S7: weight-12 lifted products over
    # C_13 x| C_9 (y x y^-1 = x^3), C_37 and Dic_7, n = |G| (n_A n_B + m_A m_B).
    for name, n, k, weights in (
        ("sce585-2606.24808", 585, 121, ({12}, {12})),
        ("sce592-2606.24808", 592, 83, ({10}, {12})),
        ("sce560-2606.24808", 560, 130, ({12}, {12})),
    ):
        h_x, h_z = REGISTRY[name].build()
        assert h_x.shape[1] == h_z.shape[1] == n
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
        assert (set(h_x.sum(axis=1)), set(h_z.sum(axis=1))) == weights
    # Words x^i y^j sit at index i b + j.  Q_16 = Dic_4 has the single
    # involution x^4 = y^2 (index 8); C_13 x|_3 C_9 is non-abelian with
    # y x y^-1 = x^3 (index 27); b = 1 is the cyclic group.
    q16 = np.array(metacyclic_table(8, 2, -1, 4))
    assert [g for g in range(1, 16) if q16[g, g] == 0] == [8]
    g = np.array(metacyclic_table(13, 9, 3))
    x, y = 9, 1
    y_inv = int(np.flatnonzero(g[y] == 0)[0])
    assert g[g[y, x], y_inv] == 27
    assert not np.array_equal(g, g.T)
    cyclic = np.add.outer(np.arange(37), np.arange(37)) % 37
    assert np.array_equal(np.array(metacyclic_table(37, 1, 1)), cyclic)
    with pytest.raises(ValueError):
        metacyclic_table(13, 2, 3)  # 3^2 != 1 mod 13
    with pytest.raises(ValueError):
        metacyclic_table(8, 2, -1, 3)  # y^2 = x^3 is not fixed by y


def test_quasi_dyadic_reproduces_published_parameters() -> None:
    from qec_transversal.codes import quasi_dyadic

    # arXiv:2605.03631: dual-containing quasi-dyadic codes, H_X = H_Z = H.
    # Construction A (Table IX: a 5 x 8 array of dyadic permutation blocks,
    # D[i][j] = Q[j ^ a_i]) and Construction B (Table X: one block-row of four
    # weight-3 dyadic blocks).
    for name, n, k, row_weight, column_weight in (
        ("qd128k24-2605.03631", 128, 24, 8, 5),
        ("qd128k64-2605.03631", 128, 64, 12, 3),
    ):
        h_x, h_z = REGISTRY[name].build()
        assert np.array_equal(h_x, h_z)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
        assert set(h_x.sum(axis=1)) == {row_weight}
        assert set(h_x.sum(axis=0)) == {column_weight}
    # A dyadic block is M[a, b] = m[a ^ b]; two even-weight blocks square to 0.
    h, _ = quasi_dyadic(2, [[[1, 2], [0, 3]]])
    block = np.array([[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]])
    assert np.array_equal(h[:, :4], block)
    with pytest.raises(ValueError):
        quasi_dyadic(2, [[[0], [1], [2]]])  # three permutation blocks: H H^T = I
    with pytest.raises(ValueError):
        quasi_dyadic(2, [[[0, 4]]])  # position outside the 4 x 4 block


def test_small_color_codes_reproduce_published_parameters() -> None:
    from itertools import combinations

    from qec_transversal.codes import small_color_code

    # arXiv:2611.23420: the [[18,6,3]] (rate-1/3 hexagonal family) and the
    # [[20,4,4]] (rate-1/5 6.6.6 family) color codes, H_X = H_Z.
    for label, name, (n, k, d), weights in [
        ("18_6_3", "color18-2611.23420", (18, 6, 3), [6] * 6),
        ("20_4_4", "color20-2611.23420", (20, 4, 4), [6, 6, 4, 6, 6, 4, 6, 6]),
    ]:
        h_x, h_z = small_color_code(label)
        assert h_x.shape == ((n - k) // 2, n)  # independent face checks
        assert (h_x == h_z).all()
        assert list(h_x.sum(axis=1)) == weights
        assert not ((h_x.astype(np.int64) @ h_x.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
        assert (h_x == REGISTRY[name].build()[0]).all()
        # Every qubit lies on at most three faces (a 2D color-code lattice).
        assert h_x.sum(axis=0).max() == 3
        # Exact distance: no logical operator below weight d, one at weight d.
        r = rank(h_x)

        def logical(support: tuple[int, ...]) -> bool:
            v = np.zeros(n, np.uint8)
            v[list(support)] = 1
            return not ((h_x.astype(np.int64) @ v) % 2).any() and rank(np.vstack([h_x, v])) > r

        assert not any(logical(s) for w in range(1, d) for s in combinations(range(n), w))
        assert any(logical(s) for s in combinations(range(n), d))


def test_mixed_boundary_color_code_reproduces_published_parameters() -> None:
    from itertools import combinations

    from qec_transversal.codes import small_color_code

    # arXiv:2611.23420 Eq. (48): the [[20,4,4]] with mixed color and Pauli
    # boundaries.  Six faces carry an X and a Z check; at the Pauli
    # boundaries two weight-4 faces carry only X and two only Z.
    h_x, h_z = small_color_code("20_4_4_pauli")
    assert h_x.shape == h_z.shape == (8, 20)
    assert list(h_x.sum(axis=1)) == [6, 6, 4, 6, 6, 6, 6, 4]
    assert list(h_z.sum(axis=1)) == [6, 6, 4, 6, 6, 4, 6, 6]
    shared = {tuple(r) for r in h_x.tolist()} & {tuple(r) for r in h_z.tolist()}
    assert len(shared) == 6
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (20, 4)
    built = REGISTRY["color20pauli-2611.23420"].build()
    assert (h_x == built[0]).all() and (h_z == built[1]).all()

    # Exact distance 4 for both logical types.
    def distance(checks: np.ndarray, stabilizers: np.ndarray) -> int:
        r = rank(stabilizers)
        for w in range(1, 21):
            for s in combinations(range(20), w):
                v = np.zeros(20, np.uint8)
                v[list(s)] = 1
                if not ((checks.astype(np.int64) @ v) % 2).any() and rank(np.vstack([stabilizers, v])) > r:
                    return w
        raise AssertionError("no logical operator")

    assert distance(h_z, h_x) == 4  # X-type logicals
    assert distance(h_x, h_z) == 4  # Z-type logicals


def test_annealed_css_codes_reproduce_published_parameters() -> None:
    from itertools import combinations

    from qec_transversal.codes import annealed_css_code

    # arXiv:2607.19574v2 Appendix F and Table 1: stabilizer generators as
    # printed.  Per code: [[n, k, d]], generator weights, whether H_X = H_Z
    # (SWEL codes), and the published number of minimum-weight nontrivial
    # logical operators of each type.
    for label, name, (n, k, d), weights, self_dual, min_weight_logicals in [
        ("swel_20_4_4", "swel20k4-2607.19574", (20, 4, 4), [8] * 8, True, 5),
        ("swel_20_6_4", "swel20k6-2607.19574", (20, 6, 4), [6, 6, 6, 8, 8, 8, 8], True, 53),
        ("css_22_4_5", "css22k4-2607.19574", (22, 4, 5), [5] + [7] * 8, False, 63),
    ]:
        h_x, h_z = annealed_css_code(label)
        assert h_x.shape == h_z.shape == ((n - k) // 2, n)
        assert sorted(h_x.sum(axis=1)) == weights and sorted(h_z.sum(axis=1)) == weights
        assert bool((h_x == h_z).all()) is self_dual
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
        built = REGISTRY[name].build()
        assert (h_x == built[0]).all() and (h_z == built[1]).all()

        # Exact distance and minimum-weight logical counts, both types.
        def logicals(checks: np.ndarray, stabilizers: np.ndarray, weight: int) -> int:
            r = rank(stabilizers)
            count = 0
            for s in combinations(range(n), weight):
                v = np.zeros(n, np.uint8)
                v[list(s)] = 1
                if not ((checks.astype(np.int64) @ v) % 2).any() and rank(np.vstack([stabilizers, v])) > r:
                    count += 1
            return count

        for checks, stabilizers in [(h_z, h_x), (h_x, h_z)]:
            assert not any(logicals(checks, stabilizers, w) for w in range(1, d))
            assert logicals(checks, stabilizers, d) == min_weight_logicals


def test_weight_six_generalized_bicycle_codes_reproduce_published_parameters() -> None:
    from itertools import combinations

    # arXiv:2611.37930 Thm. 1 with beta = l - 1 and m = t^2: a = 1 + z^l,
    # b = (1 + z^(l-1))(1 + z^(tl)) over Z_{l t^2} is a
    # [[2 l t^2, 2l, min(3l - 2, t)]] code with weight-6 checks.  Rows of
    # Table I: Family I (l = s + 1, t = s), II (l = t = s), III (l = s,
    # t = 3s - 2), with the instances Sec. IV-G names.
    def build(l: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        return generalized_bicycle(l * t * t, [0, l], [0, l - 1, t * l, t * l + l - 1])

    published = [
        (3, 2, 24, 6), (4, 3, 72, 8),  # Family I, s = 2, 3
        (2, 2, 16, 4), (3, 3, 54, 6), (4, 4, 128, 8),  # Family II, s = 2, 3, 4
        (2, 4, 64, 4), (3, 7, 294, 6),  # Family III, s = 2, 3
    ]
    for l, t, n, k in published:
        h_x, h_z = build(l, t)
        size = l * t * t
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {6}
        assert set(h_x[:, :size].sum(axis=0)) == {2} and set(h_x[:, size:].sum(axis=0)) == {4}
        assert set(h_z[:, :size].sum(axis=0)) == {4} and set(h_z[:, size:].sum(axis=0)) == {2}
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k) == (2 * size, 2 * l)

    for name, (l, t) in [("gb128-2611.37930", (4, 4)), ("gb294-2611.37930", (3, 7))]:
        h_x, h_z = build(l, t)
        built = REGISTRY[name].build()
        assert (h_x == built[0]).all() and (h_z == built[1]).all()
        assert REGISTRY[name].d == min(3 * l - 2, t)

    # Exact distance min(3l - 2, t) on the two smallest Family II members.
    def distance(checks: np.ndarray, stabilizers: np.ndarray, upto: int) -> int:
        n = checks.shape[1]
        columns = [int("".join(map(str, checks[:, j])), 2) for j in range(n)]
        r = rank(stabilizers)
        for w in range(1, upto + 1):
            for s in combinations(range(n), w):
                syndrome = 0
                for j in s:
                    syndrome ^= columns[j]
                if syndrome:
                    continue
                v = np.zeros(n, np.uint8)
                v[list(s)] = 1
                if rank(np.vstack([stabilizers, v])) > r:
                    return w
        raise AssertionError("no logical operator")

    for l, t in [(2, 2), (3, 3)]:
        h_x, h_z = build(l, t)
        assert distance(h_z, h_x, t) == t  # X-type logicals
        assert distance(h_x, h_z, t) == t  # Z-type logicals


def test_affine_plane_lift_hypergraph_product_reproduces_published_parameters() -> None:
    from itertools import combinations

    from qec_transversal.codes import affine_plane_lift_seed
    from qec_transversal.utils.gf2 import nullspace

    # arXiv:2611.35502 App. E.1: the 9 x 12 point-line incidence matrix of
    # AG(2,3) and its connected two-sheet lift give the [[225,9,6]] and
    # [[900,36,6]] hypergraph products.
    plane = affine_plane_lift_seed()
    meet = plane.astype(np.int64) @ plane.T.astype(np.int64)
    assert (meet == 1 + 3 * np.eye(9, dtype=np.int64)).all()  # two points, one line

    for sheets, n, k in [(1, 225, 9), (2, 900, 36)]:
        seed = affine_plane_lift_seed(sheets)
        assert seed.shape == (9 * sheets, 12 * sheets)
        assert set(seed.sum(axis=1)) == {4} and set(seed.sum(axis=0)) == {3}
        assert rank(seed) == 9 * sheets
        # The first six columns sum to zero; deleting column 6 of every sheet
        # leaves rank nine per sheet.
        assert not (seed[:, :6].sum(axis=1) % 2).any()
        keep = [c for c in range(12 * sheets) if c % 12 != 6]
        assert rank(seed[:, keep]) == 9 * sheets
        # Connected Tanner graph.
        adjacency = (seed.astype(np.int64) @ seed.T.astype(np.int64)) > 0
        reach = np.linalg.matrix_power(adjacency.astype(np.int64), 9 * sheets) > 0
        assert reach.all()
        # The classical kernel has minimum weight six.
        kernel = np.asarray(nullspace(seed), dtype=np.uint8)
        assert len(kernel) == 3 * sheets
        weights = [
            int(np.bitwise_xor.reduce(kernel[list(c)], axis=0).sum())
            for r in range(1, len(kernel) + 1)
            for c in combinations(range(len(kernel)), r)
        ]
        assert min(weights) == 6
        h_x, h_z = hypergraph_product(seed, seed)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {7}
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)

    built = REGISTRY["hgp900-2611.35502"].build()
    assert (h_x == built[0]).all() and (h_z == built[1]).all()


def test_clustered_cyclic_codes_reproduce_published_parameters() -> None:
    from qec_transversal.codes import coset_lifted_product, metacyclic_table

    # arXiv:2603.05398, Def. 1 and the appendix "Representative CC codes":
    # lifted products over F_2[x]/(x^l + 1) of square seeds with binomial
    # entries (u, v) = x^u + x^v; [[2 l n_a n_b, 2 n_a n_b]], weight-8 checks.
    def build(lift, a, b):
        as_lists = lambda seed: [[list(entry) for entry in row] for row in seed]  # noqa: E731
        return coset_lifted_product(metacyclic_table(lift, 1, 1), [0], as_lists(a), as_lists(b))

    published = [
        (3, [[(0, 1), (0, 2)], [(0, 1), (0, 1)]], [[(0, 2), (0, 2)], [(0, 1), (0, 2)]], 24, 8),
        (5, [[(1, 3), (1, 4)], [(1, 4), (1, 4)]], [[(0, 1), (3, 4)], [(0, 4), (0, 4)]], 40, 8),
        (7, [[(1, 3), (2, 5)], [(0, 3), (0, 2)]], [[(2, 6), (4, 5)], [(0, 6), (0, 4)]], 56, 8),
        (17, [[(2, 15), (4, 13)], [(4, 13), (4, 8)]], [[(8, 9), (1, 16)], [(1, 16), (14, 15)]], 136, 8),
        (
            3,
            [[(), (1, 2), (0, 1)], [(1, 2), (), (1, 2)], [(0, 2), (1, 2), ()]],
            [[(1, 2), (1, 2), ()], [(1, 2), (), (1, 2)], [(), (1, 2), (1, 2)]],
            54,
            18,
        ),
        (
            11,
            [[(1, 10), (5, 6), ()], [(5, 6), (), (1, 10)], [(), (1, 10), (5, 6)]],
            [[(2, 9), (2, 9), ()], [(2, 9), (), (4, 7)], [(), (4, 7), (3, 8)]],
            198,
            18,
        ),
    ]
    for lift, a, b, n, k in published:
        h_x, h_z = build(lift, a, b)
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert set(h_x.sum(axis=1)) == set(h_z.sum(axis=1)) == {8}
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k) == (2 * lift * len(a) * len(b), 2 * len(a) * len(b))
        # Clustered basis: the all-ones vector of every length-l cluster
        # commutes with all checks of both types.
        for cluster in range(n // lift):
            assert not (h_x[:, cluster * lift : (cluster + 1) * lift].sum(axis=1) % 2).any()
            assert not (h_z[:, cluster * lift : (cluster + 1) * lift].sum(axis=1) % 2).any()

    for name, row in [("cc136-2603.05398", published[3]), ("cc198-2603.05398", published[5])]:
        h_x, h_z = build(*row[:3])
        built = REGISTRY[name].build()
        assert (h_x == built[0]).all() and (h_z == built[1]).all()


def test_cp3_two_form_code_reproduces_published_parameters() -> None:
    from itertools import combinations

    from qec_transversal.codes import cp3_18_facets, simplicial_two_form

    # arXiv:2611.38233 Sec. V A on the 18-vertex CP^3 of arXiv:1012.3235.
    facets = cp3_18_facets()
    assert len(facets) == len(set(facets)) == 622
    faces = [{face for facet in facets for face in combinations(facet, size)} for size in range(1, 8)]
    assert [len(f) for f in faces] == [18, 153, 783, 2110, 3021, 2177, 622]
    assert sum((-1) ** i * len(f) for i, f in enumerate(faces)) == 4  # Euler characteristic of CP^3
    # Pseudomanifold: every 5-simplex lies in exactly two facets.
    assert all(sum(set(ridge) <= set(facet) for facet in facets) == 2 for ridge in sorted(faces[5])[:200])

    h_x, h_z = simplicial_two_form(facets)
    assert h_x.shape == (153, 783) and h_z.shape == (2110, 783)
    assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
    assert set(h_z.sum(axis=1)) == {4}
    assert min(h_x.sum(axis=1)) == 8 and max(h_x.sum(axis=1)) == 16
    assert rank(h_x) == 136 and rank(h_z) == 646
    code = CSSCode(h_x, h_z)
    assert (code.n, code.k) == (783, 1)
    built = REGISTRY["cp783-2611.38233"].build()
    assert (h_x == built[0]).all() and (h_z == built[1]).all()

    # d_Z = 4: some empty tetrahedron has a boundary that is a nontrivial
    # 2-cycle, i.e. a weight-4 Z logical operator.
    triangles = sorted(faces[2])
    index = {triangle: column for column, triangle in enumerate(triangles)}
    stabilizer_rank = rank(h_z)
    found = False
    for tetrahedron in combinations(range(18), 4):
        boundary = list(combinations(tetrahedron, 3))
        if tetrahedron in faces[3] or any(triangle not in index for triangle in boundary):
            continue
        vector = np.zeros(783, dtype=np.uint8)
        vector[[index[triangle] for triangle in boundary]] = 1
        assert not (h_x.astype(np.int64) @ vector % 2).any()
        if rank(np.vstack([h_z, vector])) > stabilizer_rank:
            found = True
            break
    assert found


def test_punctured_bivariate_bicycle_codes_reproduce_published_parameters() -> None:
    from qec_transversal.codes import bivariate_bicycle, punctured_bivariate_bicycle

    # arXiv:2612.11514 Table 3 (rows as printed): l, m, kept rows, A, B and
    # the published [[n, k]]; the number of kept checks per type is J*m.
    a_476 = [(0, 3), (1, 0), (4, 15), (6, 12), (11, 4), (11, 6), (12, 14), (13, 4)]
    b_476 = [(1, 8), (4, 16), (6, 7), (7, 4), (9, 9), (12, 8), (13, 8), (13, 13)]
    a_90 = [(0, 1), (1, 4), (2, 2), (3, 2), (4, 4)]
    b_90 = [(0, 0), (1, 2), (2, 1), (3, 5), (4, 4)]
    for l, m, kept, a, b, (n, k), redundant in [
        (14, 17, range(8), a_476, b_476, (476, 204), 0),
        # [[90,40,6]]: two kept checks of each type are products of the others.
        (5, 9, range(3), a_90, b_90, (90, 40), 2),
    ]:
        h_x, h_z = punctured_bivariate_bicycle(l, m, a, b, kept)
        weight = len(a) + len(b)
        assert h_x.shape == h_z.shape == (len(kept) * m, n)
        assert (h_x.sum(axis=1) == weight).all() and (h_z.sum(axis=1) == weight).all()
        assert not ((h_x.astype(np.int64) @ h_z.T.astype(np.int64)) % 2).any()
        assert rank(h_x) == rank(h_z) == len(kept) * m - redundant
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (n, k)
        # Every qubit stays in at least one kept check of each type.
        assert h_x.sum(axis=0).min() >= 1 and h_z.sum(axis=0).min() >= 1
        # The kept checks are exactly the parent's rows with first label in kept.
        parent_x, parent_z = bivariate_bicycle(l, m, a, b)
        rows = [i * m + j for i in kept for j in range(m)]
        assert (h_x == parent_x[rows]).all() and (h_z == parent_z[rows]).all()

    built = REGISTRY["pbb476-2612.11514"].build()
    h_x, h_z = punctured_bivariate_bicycle(14, 17, a_476, b_476, range(8))
    assert (built[0] == h_x).all() and (built[1] == h_z).all()
    with pytest.raises(ValueError):
        punctured_bivariate_bicycle(5, 9, a_90, b_90, [5])


def test_two_level_hermitian_codes_match_the_f4_construction() -> None:
    from qec_transversal.codes.registry import _two_level_h2

    # arXiv:2612.19804 Sec. 5.5 (Prop. 5.11, Table 4), rebuilt over
    # F_4 = {0, 1, w, w^2} (coded 0..3) from monomial evaluations on the affine
    # points of the Hermitian curve Y^2 + Y = X^3: constituent
    # C = (F_4^8 (x) B_-) + (A (x) B), check code (F_4^8 (x) B_-) + (A_-^(2) (x) B).
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]

    def power(a: int, e: int) -> int:
        return 1 if e == 0 else mul[a][power(a, e - 1)]

    points = [(x, y) for x in range(4) for y in range(4) if mul[y][y] ^ y == power(x, 3)]
    assert len(points) == 8
    box = [(i, j) for i in range(4) for j in range(2)]
    sets = {5: [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1)]}
    sets[7] = sets[5] + [(1, 1), (2, 1)]

    def ev(monomials):
        return [[mul[power(x, i)][power(y, j)] for x, y in points] for i, j in monomials]

    def perp(monomials):  # reflected complement, T = X^3 Y
        return [m for m in box if (3 - m[0], 1 - m[1]) not in monomials]

    def two_level(a, b_minus, b):  # (F_4^8 (x) b_minus) + (a (x) b) as F_4 words
        unit = [[int(p == q) for q in range(8)] for p in range(8)]
        return [[mul[s][t] for s in u for t in v] for u, v in [(u, v) for u in unit for v in b_minus] + [(u, v) for u in a for v in b]]

    def symplectic(words):  # 1 -> X, w -> Z; an F_4-linear code is spanned by v and w v
        rows = [[mul[s][c] for c in v] for v in words for s in (1, 2)]
        return np.array([[c & 1 for c in r] + [c >> 1 for c in r] for r in rows], dtype=np.uint8)

    for (l1, l2), k in {(5, 5): 4, (7, 5): 12, (5, 7): 12, (7, 7): 36}.items():
        a, b = ev(sets[l1]), ev(sets[l2])
        a_minus, b_minus = ev(perp(sets[l1])), ev(perp(sets[l2]))
        a_minus_frobenius = [[mul[c][c] for c in v] for v in a_minus]
        checks = symplectic(two_level(a_minus_frobenius, b_minus, b))
        constituent = symplectic(two_level(a, b_minus, b))
        # The check code is the trace-Hermitian dual of the constituent:
        # it commutes with it and the two dimensions add up to 2n.
        x, z = checks[:, :64].astype(np.int64), checks[:, 64:].astype(np.int64)
        cx, cz = constituent[:, :64].astype(np.int64), constituent[:, 64:].astype(np.int64)
        assert not ((x @ cz.T + z @ cx.T) % 2).any()
        assert rank(checks) == 64 - k and rank(constituent) == 64 + k

        h_x, h_z = _two_level_h2(l1, l2)()
        assert (h_x == h_z).all() and (h_x.sum(axis=1) % 4 == 0).all()
        code = CSSCode(h_x, h_z)
        assert (code.n, code.k) == (64, k)
        # Same stabilizer group as the F_4 route.
        zero = np.zeros_like(h_x)
        css = np.vstack([np.hstack([h_x, zero]), np.hstack([zero, h_z])])
        assert rank(css) == 64 - k == rank(np.vstack([css, checks]))

    for name, (l1, l2) in {"tl64k4-2612.19804": (5, 5), "tl64k12-2612.19804": (7, 5)}.items():
        built = REGISTRY[name].build()
        assert (built[0] == _two_level_h2(l1, l2)()[0]).all() and (built[1] == built[0]).all()
