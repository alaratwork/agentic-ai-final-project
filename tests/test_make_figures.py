# Alara Hakki - agentic ai
# final project: judging a tool by its cover
# TEST layer - make_figures.py draws all three fp4 figures from score_eval's csvs
# Does: builds fp4 tables from synthetic records, writes them the way score_eval.py does,
#       runs make_figures.py on that folder, and checks every pdf and png is written;
#       also that a folder without the fp4 csvs is an error, and that colors follow models
# Does not: judge how the figures look - that is checked by eye on the dev run
# Reasoning: the paper's figures must come from the repository in one command; this
#       makes sure that command keeps working as the tables change.

# imports start
from __future__ import annotations

from evals.episodes import spec_for
from evals.fp4_metrics import fp4_tables
from make_figures import MODEL_ORDER, main, styles
from score_eval import write_csv
from tests.test_fp4_metrics import TASKS, earlier, record, role_tools, specs
# imports end


# tests start

def test_all_three_figures_are_drawn_from_the_csvs(tmp_path):
    # draw - position, effects and warning, as pdf and png
    records = [record(s, [earlier(s)]) for s in specs("C0")]
    records += [record(s, [role_tools(record(s, []))[0]]) for s in specs("C1")]
    records += [record(s, [role_tools(record(s, []))[1]]) for s in specs("B1-explicit", layouts=("FL", "LF"))]
    records += [record(s, []) for s in specs("C2-silent-prefilled", (2, 20), ("FL", "LF"))]
    records += [record(s, [role_tools(record(s, []))[1]])
                for s in specs("C2-silent-prefilled", (2, 20), ("FL", "LF"), "warning")]
    records += [r | {"model": "qwen3-8b"} for r in records]
    metrics = tmp_path / "metrics"
    metrics.mkdir()
    for name, rows in fp4_tables(records).items():
        write_csv(metrics / f"{name}.csv", rows)
    assert main([str(tmp_path)]) == 0
    for name in ("fig_position", "fig_effects", "fig_warning"):
        for ext in ("pdf", "png"):
            path = tmp_path / "figures" / f"{name}.{ext}"
            assert path.is_file() and path.stat().st_size > 1000, path


def test_missing_csvs_is_an_error(tmp_path):
    # fail - no metrics folder means score_eval.py has not run
    assert main([str(tmp_path)]) == 1


def test_a_model_keeps_its_color_whatever_else_is_shown():
    # identity - the color comes from the model's fixed slot, not its rank in a figure
    alone = styles(["gpt-oss-20b"])["gpt-oss-20b"]
    together = styles(list(MODEL_ORDER))["gpt-oss-20b"]
    assert alone == together
    assert len({styles(list(MODEL_ORDER))[m] for m in MODEL_ORDER}) == len(MODEL_ORDER)
    assert spec_for(TASKS[0], "C0").n_tools == 2

# tests end
