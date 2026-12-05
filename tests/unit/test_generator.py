"""Unit tests for deterministic generator SHA-256 and adversarial parity/invariant checks."""

from __future__ import annotations

from decimal import Decimal

import pytest

from yubi_bond.config import EngineConfig
from yubi_bond.curves import DiscountCurve
from yubi_bond.engine import prepare, price_fast, price_reference, to_results
from yubi_bond.exceptions import ParityError
from yubi_bond.fast.packing import pack
from yubi_bond.io import generate_sample, sha256_of
from yubi_bond.parity import check_invariants, check_parity

EXPECTED_SAMPLE64_SHA256 = "7b58c3662a040930ed20e8a7f908c45a884f49417bfc36ee074a58eb71dc77d8"


def test_generator_canonical_sha256_pinned() -> None:
    """Assert generated 64-bond sample portfolio is bit-identical across runs."""
    cfg = EngineConfig(n_sample_bonds=64)
    terms1, market1 = generate_sample(cfg)
    terms2, market2 = generate_sample(cfg)
    sha1 = sha256_of({"terms": terms1, "market": market1})
    sha2 = sha256_of({"terms": terms2, "market": market2})
    assert sha1 == sha2
    assert sha1 == EXPECTED_SAMPLE64_SHA256


def test_check_parity_and_invariants_adversarial_self_tests() -> None:
    """Adversarial self-tests: injected parity/I1 violations and empty checked==0 must fail."""
    cfg = EngineConfig(n_sample_bonds=12)
    terms, market = generate_sample(cfg)
    bonds = prepare(terms, market, cfg)
    ref = price_reference(bonds, market, cfg)
    dc = DiscountCurve(market.curve)
    batch = pack([b.view for b in bonds], [b.terms for b in bonds], [b.quote for b in bonds], dc, market.value_date)
    fast = to_results(batch, price_fast(batch, cfg), cfg)

    # Clean check passes
    assert check_parity(ref, fast, cfg).passed is True
    assert all(c.passed for c in check_invariants(bonds, ref, cfg))

    # Inject 2e-9 drift into fast dirty price -> check_parity must fail and raise ParityError
    bad_fast = list(fast)
    bad_fast[0] = bad_fast[0].model_copy(update={"dirty": bad_fast[0].dirty + Decimal("2E-9")})
    chk_bad = check_parity(ref, bad_fast, cfg)
    assert chk_bad.passed is False
    assert chk_bad.worst_isin == bad_fast[0].isin
    with pytest.raises(ParityError):
        check_parity(ref, bad_fast, cfg, raise_on_fail=True)

    # Inject 1-grid-unit (1e-16) I1 mismatch into ref clean -> check_invariants must flag I1
    bad_ref = list(ref)
    bad_ref[0] = bad_ref[0].model_copy(update={"clean": bad_ref[0].clean + Decimal("1E-16")})
    inv_bad = {c.id: c for c in check_invariants(bonds, bad_ref, cfg)}
    assert inv_bad[1].passed is False
    assert inv_bad[1].worst_isin == bad_ref[0].isin

    # Empty batch (checked == 0) cannot pass vacuously
    assert check_parity((), (), cfg).passed is False
    inv_empty = check_invariants((), (), cfg)
    assert all(not c.passed for c in inv_empty)
