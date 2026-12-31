"""Step 2: load the two Kaggle CSVs into DuckDB and build the joined table `txn`."""
from frl.config import DATA, DB_PATH
from frl.db import connect, run_script

FILES = ("train_transaction.csv", "train_identity.csv")


def main(data_dir=DATA, db_path=DB_PATH):
    if missing := [f for f in FILES if not (data_dir / f).exists()]:
        raise SystemExit(f"Missing {missing} in {data_dir}: download them from Kaggle first.")
    with connect(db_path) as con:
        run_script(con, "01_load.sql", data=data_dir.as_posix())
        for t in ("transactions", "identity", "txn"):
            print(f"{t:>12}: {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:,} rows")


if __name__ == "__main__":
    main()
