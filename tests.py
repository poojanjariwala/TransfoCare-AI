# OWNER: Hardik
# Automated tests: run with  pytest tests.py
# Rehearsal build made with AI help (Claude). Write fresh code at the finale.

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from dga import *

def gas(h2, ch4, c2h6, c2h4, c2h2):
    return dict(zip(GASES, [h2, ch4, c2h6, c2h4, c2h2]))

def table(**change):
    return pd.DataFrame([{"date": "2026-01-01", **gas(10, 10, 10, 10, 0), **change}])

@pytest.mark.parametrize("m,e,a,zone", [(99, 1, 0, "PD"), (80, 19, 1, "T1/T2"), (30, 69, 1, "T3"),
                                        (50, 10, 40, "D1"), (30, 30, 40, "D2"), (60, 30, 10, "DT")])
def test_duval(m, e, a, zone):
    assert duval(gas(0, m, 0, e, a)) == zone

@pytest.mark.parametrize("values,fault", [((100, 5, 100, 10, 0), "PD"), ((100, 30, 10, 20, 40), "D1"),
                                          ((100, 50, 10, 50, 50), "D2"), ((10, 100, 10, 80, 1), "T3"),
                                          ((10, 100, 50, 100, 1), "T1/T2"), ((0, 0, 0, 0, 0), "ND")])
def test_iec(values, fault):
    assert iec_ratio(gas(*values)) == fault

def test_health_limits():
    assert health(gas(100, 120, 65, 50, 1))[1] == "Good"
    assert health(gas(101, 0, 0, 0, 0))[1] == "Fair"
    assert health(gas(0, 0, 0, 0, 36))[1] == "Critical"

def test_gate():
    assert gate("D1", "D1") == "AGREE"
    assert gate("D1", "D2") == "REVIEW"

def test_early_warning_below_first_limit():
    h = clean_history(pd.concat([table(H2=40), table(H2=90, date="2026-02-01")]))
    assert [g for g, _ in trend(h)] == ["H2"]

def test_flat_history_is_quiet():
    h = clean_history(pd.concat([table(), table(date="2026-02-01")]))
    assert trend(h) == [] and trend(h.head(1)) == []

def test_weeks_to_critical():
    assert weeks_to_critical(gas(0, 0, 0, 0, 20), [("C2H2", 7.5)]) == {"C2H2": 8.6}
    assert weeks_to_critical(gas(0, 0, 0, 0, 40), [("C2H2", 7.5)]) == {"C2H2": 0.0}

def test_fleet_order():
    ranked = rank_fleet(clean_history(pd.read_csv("fleet_sample.csv")))
    assert list(ranked["transformer_id"]) == ["TR-02", "TR-03", "TR-01"]

@pytest.mark.parametrize("bad", [dict(H2="abc"), dict(H2=-1), dict(H2=float("inf")),
                                 dict(date="hello"), dict(date=None)])
def test_bad_input_rejected(bad):
    with pytest.raises(ValueError):
        clean_history(table(**bad))

def test_missing_column_empty_and_duplicate():
    for df in (table().drop(columns="H2"), table().iloc[0:0], pd.concat([table(), table()])):
        with pytest.raises(ValueError):
            clean_history(df)

def test_header_case_and_spaces():
    df = table().rename(columns={"H2": " h2 ", "date": "Date"})
    assert list(clean_history(df).columns) == ["transformer_id", "date", *GASES]

def test_app_runs():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception and len(at.metric) == 2

def test_app_healthy_sample():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    for box, v in zip(at.number_input, [10, 10, 5, 5, 0]):
        box.set_value(float(v))
    at.run()
    assert not at.exception and "No fault indicated" in [h.value for h in at.subheader]
