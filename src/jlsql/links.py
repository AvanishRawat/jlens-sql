"""Which columns does a query really use, and which only link two tables or count rows?

An unneeded join names extra columns (its keys) without asking for the wrong information, so
those must not turn a wrong answer into a "wrong-column" error. SQLite tells us which columns a
query read but not what for, so here the SQL is parsed (sqlglot) and every mention is judged.

A mention is harmless when it is
  - one side of a normal link: a.x = b.y, a.x IN (SELECT b.y ...) or a.x = (SELECT b.y ...),
    where the database declares that x and y belong together; or
  - COUNT(x), which counts rows like COUNT(*) does. COUNT(DISTINCT x) depends on x, so it isn't.
Every other mention (shown, filtered, grouped, sorted, or joined to a column it doesn't belong
with) is a real use.
"""

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from jlsql.data import Schema


def parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None


def has_star(sql: str) -> bool:
    """SELECT * or SELECT t.*, anywhere in the query. COUNT(*) doesn't count."""
    tree = parse(sql)
    return tree is not None and any(not isinstance(s.parent, exp.Count) for s in tree.find_all(exp.Star))


class Links:
    """Which pairs of columns belong together in one database."""

    def __init__(self, schema: Schema):
        self.schema = schema
        # Columns joined by declared foreign keys form groups: two foreign keys that point at
        # the same column also match each other.
        self.group = list(range(len(schema.columns)))
        for a, b in schema.foreign_keys:
            old, new = self.group[a], self.group[b]
            self.group = [new if g == old else g for g in self.group]
        self.linked_tables = {self._tables(a, b) for a, b in schema.foreign_keys}

    def _tables(self, a: int, b: int) -> frozenset[str]:
        return frozenset(self.schema.columns[i].table.lower() for i in (a, b))

    def normal(self, a: int | None, b: int | None) -> bool:
        if a is None or b is None:
            return False
        if self.group[a] == self.group[b]:
            return True
        # Spider's databases don't declare every link. If none is declared between two tables,
        # columns with the same name are taken to belong together. "id" and "name" are not:
        # they mean something different in every table.
        name = self.schema.columns[a].name.lower()
        return (self._tables(a, b) not in self.linked_tables and name not in ("id", "name")
                and name == self.schema.columns[b].name.lower())


def real_uses(schema: Schema, sql: str) -> tuple[set[int], set[str]] | None:
    """(columns with at least one real use, names of mentions we couldn't trace to a column).
    None if the SQL can't be parsed."""
    tree = parse(sql)
    if tree is None:
        return None
    try:
        scopes = {id(s.expression): s for s in traverse_scope(tree)}
    except sqlglot.errors.SqlglotError:
        return None
    index = {(c.table.lower(), c.name.lower()): i for i, c in enumerate(schema.columns)}
    links = Links(schema)

    def resolve(col: exp.Column) -> int | None:
        select = col.parent_select
        return _resolve(scopes.get(id(select)), col.table.lower(), col.name.lower(), index)

    used, unknown = set(), set()
    for col in tree.find_all(exp.Column):
        if isinstance(col.this, exp.Star):
            continue
        i = resolve(col)
        if i is None:
            unknown.add(col.name.lower())
        elif not _harmless(col, resolve, links):
            used.add(i)
    for join in tree.find_all(exp.Join):  # JOIN t USING (x)
        scope = scopes.get(id(join.parent_select or join.parent))
        for name in join.args.get("using") or ():
            sides = [_lookup(s, name.name.lower(), index) for s in (scope.sources.values() if scope else ())]
            sides = [s for s in sides if s is not None]
            for a in sides:
                if not any(links.normal(a, b) for b in sides if b != a):
                    used.add(a)
    return used, unknown


def mentions(schema: Schema, sql: str) -> dict[int, list[tuple[int, int]]]:
    """Where each column's name is written: column -> [(start, end) characters in sql], in order.
    Aliases are followed, so T1.name and T2.name are told apart. Untraceable names are left out."""
    tree = parse(sql)
    if tree is None:
        return {}
    try:
        scopes = {id(s.expression): s for s in traverse_scope(tree)}
    except sqlglot.errors.SqlglotError:
        return {}
    index = {(c.table.lower(), c.name.lower()): i for i, c in enumerate(schema.columns)}
    found = {}
    for col in tree.find_all(exp.Column):
        place = col.this.meta if isinstance(col.this, exp.Identifier) else {}
        i = _resolve(scopes.get(id(col.parent_select)), col.table.lower(), col.name.lower(), index)
        if i is not None and "start" in place:
            found.setdefault(i, []).append((place["start"], place["end"] + 1))
    return {i: sorted(places) for i, places in found.items()}


def is_swap(schema: Schema, gold_sql: str, sql: str, gold, written, extra) -> bool:
    """For a wrong-column query: does it miss a column gold really uses AND use a different one?

    The stricter group. It leaves out queries that have every needed column plus extra ones, and
    queries whose only extra columns are the other side of one of gold's own keys. gold, written
    and extra are the column indices saved with the label. A query we can't parse isn't counted.
    """
    needed, found = real_uses(schema, gold_sql), real_uses(schema, sql)
    if needed is None or found is None:
        return False
    links = Links(schema)
    only_key_twins = all(any(links.normal(i, j) for j in gold) for i in extra)
    return not only_key_twins and not needed[0] <= found[0] | set(written)


def _resolve(scope: Scope | None, table: str, name: str, index: dict) -> int | None:
    """Follow aliases, subqueries and outer queries to the real column, as SQLite would."""
    while scope is not None:
        sources = {k.lower(): s for k, s in scope.sources.items()}
        if table and table in sources:
            return _lookup(sources[table], name, index)
        if not table:
            hits = {h for s in sources.values() if (h := _lookup(s, name, index)) is not None}
            if hits:
                return hits.pop() if len(hits) == 1 else None
        scope = scope.parent
    return None


def _lookup(source: exp.Table | Scope, name: str, index: dict) -> int | None:
    if isinstance(source, exp.Table):
        return index.get((source.name.lower(), name))
    inner = source.expression
    if not isinstance(inner, exp.Select):
        return None
    for e in inner.expressions:
        if isinstance(e, exp.Star):
            return _resolve(source, "", name, index)
        if e.alias_or_name.lower() == name:
            e = e.unalias()
            return _resolve(source, e.table.lower(), e.name.lower(), index) if isinstance(e, exp.Column) else None
    return None


def _harmless(col: exp.Column, resolve, links: Links) -> bool:
    node = col
    while isinstance(node.parent, exp.Paren):
        node = node.parent
    parent = node.parent
    if isinstance(parent, exp.Count):
        return True  # COUNT(DISTINCT x) has a Distinct in between
    other = _other_side(node, parent)
    return other is not None and links.normal(resolve(col), resolve(other))


def _other_side(node: exp.Expression, parent: exp.Expression | None) -> exp.Column | None:
    """The column that `node` is matched against, if it is matched against one."""
    if isinstance(parent, exp.Distinct):  # SELECT DISTINCT x is still that query's only output
        return None
    if isinstance(parent, exp.Select) and parent.expressions == [node] and any(e is node for e in parent.expressions):
        # the single output of a subquery: look at what the subquery is compared with
        outer = parent.parent
        while isinstance(outer, (exp.Subquery, exp.Paren)):
            parent, outer = outer, outer.parent
        if isinstance(outer, exp.In) or (isinstance(outer, exp.EQ) and _plain_condition(outer)):
            side = outer.this if outer.this is not parent else outer.expression
            side = side.unnest()
            return side if isinstance(side, exp.Column) else None
        return None
    if isinstance(parent, exp.In):
        return _only_output(parent.args.get("query"))
    if isinstance(parent, exp.EQ) and _plain_condition(parent):
        side = parent.expression if parent.this is node else parent.this
        side = side.unnest()
        return side if isinstance(side, exp.Column) else _only_output(side)
    return None


def _only_output(query: exp.Expression | None) -> exp.Column | None:
    query = query.unnest() if query is not None else None
    if isinstance(query, exp.Select) and len(query.expressions) == 1:
        out = query.expressions[0].unalias()
        return out if isinstance(out, exp.Column) else None
    return None


def _plain_condition(node: exp.Expression) -> bool:
    """The comparison must hold for every row (joined by AND only), or it isn't a link."""
    while isinstance(node.parent, (exp.And, exp.Paren)):
        node = node.parent
    return isinstance(node.parent, (exp.Join, exp.Where))
