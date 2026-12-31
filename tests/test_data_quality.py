"""Step 2: the load keeps one row per payment, and every quality check runs."""
from frl.db import connect, queries


def test_left_join_keeps_every_payment(tiny_db):
    with connect(tiny_db, read_only=True) as con:
        rc = dict(con.execute(queries("02_quality_checks.sql")["row_counts"]).fetchall())
    assert rc["txn (left join)"] == rc["transactions"] == 400
    assert rc["payments with identity"] == rc["identity"] == 100
    assert rc["identity rows with no payment"] == 0


def test_all_quality_checks_run(tiny_db):
    with connect(tiny_db, read_only=True) as con:
        results = {k: con.execute(q).df() for k, q in queries("02_quality_checks.sql").items()}
    assert all(len(df) for df in results.values())
    # Every payment falls into exactly one amount band and one device group.
    assert results["fraud_by_amount_band"].n.sum() == results["fraud_by_device"].n.sum() == 400
