<!-- OWNER: Poojan (integration and submission) -->
# TransfoCare AI: rehearsal build

## Setup (Python 3.12 recommended)
    python -m venv venv
    venv\Scripts\activate        # Windows
    source venv/bin/activate     # Mac / Linux
    pip install -r requirements.txt

## Run
    python train.py              # rebuilds model.joblib and metrics.json
    pytest tests.py              # all tests should pass
    streamlit run app.py         # opens in the browser

## Demo (about 3 minutes)
1. Type a sample: show Health Index, trust gate, Duval position, SHAP chart.
2. Upload sample.csv: trend and weeks-to-critical.
3. Upload fleet_sample.csv: fleet ranking (made-up demo values).
4. Upload bad_sample.csv: clear error instead of a crash.
5. Model accuracy tab: say plainly that Duval beats the AI alone on IEC TC 10.

## Owners
| File | Owner |
|---|---|
| dga.py | Henali |
| train.py, model.joblib, metrics.json | Dhruv |
| app.py, .streamlit/config.toml | Kiran |
| tests.py, sample.csv, bad_sample.csv, fleet_sample.csv | Hardik |
| README.md, requirements.txt, data/ | Poojan |

CSV, data and generated files carry no comments (it would break them), so their owners are listed here.

## Rehearsal
Each owner rebuilds their own file from a blank page, then explains it to the team.
Order: dga.py, train.py, app.py, tests.py. Time it, and repeat until it fits the plan.

## Limits
- Decision support only. Not validated on field data.
- Gas limits follow IEEE C57.104-2008 (an older edition); check them against the standard.
- Health score, trend thresholds and trust gate are team-designed rules.
- The trust gate was tried after seeing the IEC TC 10 results, so treat its figure as exploratory.
- The AI has no "normal" class; gases within limits and not rising are reported as no fault.
- Data: github.com/alan-456/transformer-fault-dataset and github.com/fedebenelli/DGANN. Verify usage terms.
- The finale needs code written during the event.
