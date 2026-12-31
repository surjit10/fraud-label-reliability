"""Step 3: build card-history features in DuckDB and save a short summary to results/."""
from frl.config import RESULTS
from frl.db import connect, read_sql, run_script


def build(con):
    run_script(con, "03_features.sql")


def main():
    with connect() as con:
        build(con)
        summary = con.execute(read_sql("03_feature_summary.sql")).df()
    RESULTS.mkdir(exist_ok=True)
    summary.to_csv(RESULTS / "feature_summary.csv", index=False)
    print(summary.T.to_string(header=False))


if __name__ == "__main__":
    main()
