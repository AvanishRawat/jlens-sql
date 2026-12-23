"""Spider's official difficulty level, from the parsed gold query in the dataset.

Follows eval_hardness in https://github.com/taoyds/spider/blob/master/evaluation.py (Apache-2.0),
and is checked against it. It counts clauses, nested queries and extras such as aggregates.
"""

LEVELS = ("easy", "medium", "hard", "extra")
LIKE = 9  # index of "like" in Spider's list of WHERE operators


def hardness(sql: dict) -> str:
    conds = sql["from"]["conds"][::2] + sql["where"][::2] + sql["having"][::2]
    joiners = sql["from"]["conds"][1::2] + sql["where"][1::2] + sql["having"][1::2]

    clauses = sum(bool(sql[k]) for k in ("where", "groupBy", "orderBy")) + (sql["limit"] is not None)
    clauses += max(len(sql["from"]["table_units"]) - 1, 0)
    clauses += joiners.count("or") + sum(c[1] == LIKE for c in conds)

    nested = sum(isinstance(c[i], dict) for c in conds for i in (3, 4))
    nested += sum(sql[k] is not None for k in ("intersect", "except", "union"))

    units = list(sql["select"][1]) + sql["where"][::2] + sql["groupBy"] + sql["having"]
    if sql["orderBy"]:
        units += [u[i] for u in sql["orderBy"][1] for i in (1, 2) if u[i]]
    aggregates = sum(u[0] != 0 for u in units)
    others = (aggregates > 1) + (len(sql["select"][1]) > 1) + (len(sql["where"]) > 1) + (len(sql["groupBy"]) > 1)

    if clauses <= 1 and others == 0 and nested == 0:
        return "easy"
    if nested == 0 and ((others <= 2 and clauses <= 1) or (clauses <= 2 and others < 2)):
        return "medium"
    if nested == 0 and ((others > 2 and clauses <= 2) or (2 < clauses <= 3 and others <= 2)):
        return "hard"
    if clauses <= 1 and others == 0 and nested <= 1:
        return "hard"
    return "extra"
