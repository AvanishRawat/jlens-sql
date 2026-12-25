"""Real use of a column, or only a link or a row count? One case per row of the label rule."""

import sqlite3

import pytest

from jlsql.data import Column, Schema
from jlsql.labeler import label_query
from jlsql.links import has_star, is_swap, real_uses

#          0            1              2             3          4            5                6
NAMES = ["dept.id", "dept.name", "dept.city", "emp.id", "emp.name", "emp.dept_id", "emp.boss_id",
         #  7          8            9            10             11
         "job.id", "job.emp_id", "job.title", "badge.emp_code", "emp.emp_code"]
SCHEMA = Schema("d", ("dept", "emp", "job", "badge"),
                tuple(Column(*n.split("."), "text") for n in NAMES), (0, 3, 7), ((5, 0), (8, 3)))


def real(sql):
    used, unknown = real_uses(SCHEMA, sql)
    return {NAMES[i] for i in used}, unknown


@pytest.mark.parametrize("sql, expected", [
    # normal links
    ("SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id", {"emp.name"}),
    ("SELECT e.name FROM emp e JOIN dept d ON (d.id = e.dept_id AND d.city = 'X')", {"emp.name", "dept.city"}),
    ("SELECT e.name FROM emp e, dept d WHERE e.dept_id = d.id", {"emp.name"}),
    ("SELECT name FROM emp WHERE dept_id IN (SELECT id FROM dept)", {"emp.name"}),
    ("SELECT name FROM emp WHERE dept_id NOT IN (SELECT DISTINCT id FROM dept WHERE city = 'X')", {"emp.name", "dept.city"}),
    ("SELECT name FROM emp WHERE dept_id = (SELECT id FROM dept LIMIT 1)", {"emp.name"}),
    ("SELECT name FROM emp e WHERE EXISTS (SELECT 1 FROM job j WHERE j.emp_id = e.id)", {"emp.name"}),
    ("SELECT x.name FROM emp x JOIN (SELECT emp_id AS e FROM job) y ON x.id = y.e", {"emp.name", "job.emp_id"}),
    ("SELECT E.name FROM emp AS E JOIN badge AS B ON E.emp_code = B.emp_code", {"emp.name"}),  # undeclared, same name
    ("SELECT a.name FROM emp a JOIN emp b ON a.id = b.id", {"emp.name"}),
    # links between columns that don't belong together
    ("SELECT e.name FROM emp e JOIN dept d ON e.id = d.id", {"emp.name", "emp.id", "dept.id"}),
    ("SELECT d.name FROM dept d JOIN job j ON d.id = j.id", {"dept.name", "dept.id", "job.id"}),
    ("SELECT d.name FROM dept d JOIN emp e ON d.name = e.name", {"dept.name", "emp.name"}),
    ("SELECT name FROM emp WHERE id IN (SELECT id FROM job)", {"emp.name", "emp.id", "job.id"}),
    ("SELECT e.name FROM emp e JOIN dept d ON e.dept_id = d.id OR d.city = 'X'",
     {"emp.name", "emp.dept_id", "dept.id", "dept.city"}),
    # a key that is shown, filtered, grouped or sorted on is a real use
    ("SELECT boss_id FROM emp", {"emp.boss_id"}),
    ("SELECT name FROM emp WHERE dept_id = 3", {"emp.name", "emp.dept_id"}),
    ("SELECT count(*) FROM emp GROUP BY dept_id ORDER BY id", {"emp.dept_id", "emp.id"}),
    ("SELECT e.dept_id FROM emp e JOIN dept d ON e.dept_id = d.id", {"emp.dept_id"}),
    # counting rows
    ("SELECT count(id) FROM emp", set()),
    ("SELECT name FROM emp GROUP BY name ORDER BY COUNT(dept_id)", {"emp.name"}),
    ("SELECT count(DISTINCT dept_id) FROM emp", {"emp.dept_id"}),
    # names in other places
    ("SELECT id AS n FROM emp ORDER BY n", {"emp.id"}),
    ("SELECT name FROM dept UNION SELECT name FROM emp", {"dept.name", "emp.name"}),
    ("WITH t AS (SELECT id FROM dept) SELECT e.name FROM emp e JOIN t ON e.dept_id = t.id", {"emp.name", "dept.id"}),
])
def test_real_uses(sql, expected):
    assert real(sql)[0] == expected


def test_untraced_names_are_reported():
    assert real('SELECT name FROM emp WHERE name = "Ann"') == ({"emp.name"}, {"ann"})
    assert real_uses(SCHEMA, "SELECT FROM WHERE ((") is None


def test_stars():
    assert has_star("SELECT * FROM emp") and has_star("SELECT e.* FROM emp e")
    assert has_star("SELECT name FROM emp WHERE id IN (SELECT * FROM job)")
    assert not has_star("SELECT count(*) FROM emp")


def test_label_keeps_both_rules(tmp_path):
    path = tmp_path / "d.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE dept (id, name, city); CREATE TABLE emp (id, name, dept_id, boss_id, emp_code);
        CREATE TABLE job (id, emp_id, title); CREATE TABLE badge (emp_code);
        INSERT INTO dept VALUES (1, 'A', 'X'), (2, 'B', 'Y');
        INSERT INTO emp VALUES (1, 'Ann', 1, 2, 7), (2, 'Bob', 1, 2, 8);""")
    conn.close()
    gold = "SELECT name FROM dept WHERE city = 'X'"
    unneeded = label_query(path, SCHEMA, "SELECT d.name FROM dept d JOIN emp e ON e.dept_id = d.id WHERE d.city = 'X'", gold)
    assert (unneeded.label, unneeded.label_rule1) == ("other_wrong", "wrong_column")
    assert unneeded.extra == () and unneeded.extra_rule1 == (0, 5)
    wrong = label_query(path, SCHEMA, "SELECT d.name FROM dept d JOIN emp e ON e.dept_id = d.id WHERE e.name = 'Ann' AND d.id > 1", gold)
    assert (wrong.label, wrong.extra) == ("wrong_column", (0, 4))


@pytest.mark.parametrize("sql, swap", [
    ("SELECT name FROM dept WHERE id = 1", True),                        # id instead of city
    ("SELECT id, name FROM dept WHERE city = 'X'", False),               # everything needed, plus one more
    ("SELECT e.name FROM dept d JOIN emp e ON e.dept_id = d.id WHERE d.city = 'X'", True),  # wrong table's name
    ("SELECT d.name, d.id FROM dept d WHERE d.city = 'X' AND d.id > 1", False),
])
def test_swaps(sql, swap):
    gold = "SELECT name FROM dept WHERE city = 'X'"
    gold_used, used = real_uses(SCHEMA, gold)[0], real_uses(SCHEMA, sql)[0]
    assert is_swap(SCHEMA, gold, sql, gold_used, used, used - gold_used) is swap


def test_a_key_twin_is_not_a_swap():
    gold, sql = "SELECT dept_id FROM emp", "SELECT d.id FROM dept d JOIN emp e ON e.dept_id = d.id"
    gold_used, used = real_uses(SCHEMA, gold)[0], real_uses(SCHEMA, sql)[0]
    assert used - gold_used and not is_swap(SCHEMA, gold, sql, gold_used, used, used - gold_used)
    assert not is_swap(SCHEMA, gold, "SELECT FROM WHERE ((", gold_used, used, {0})
