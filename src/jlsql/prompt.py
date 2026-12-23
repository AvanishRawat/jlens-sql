"""Question + schema -> prompt. PROVISIONAL format: the final one is chosen on build.

The schema comes first and the question last because the model reads left to right: only
tokens at or after the question can carry information about it.
"""

import re
from dataclasses import dataclass

from jlsql.data import Schema

INSTRUCTION = (
    "Write one SQLite query that answers the question, using only the tables and columns below. "
    "Reply with the SQL query only: no explanation, no code fence."
)


@dataclass(frozen=True)
class Prompt:
    text: str
    question_start: int  # character offsets into text
    question_end: int
    thinking: bool


def quote(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else f'"{name}"'


def schema_text(schema: Schema) -> str:
    blocks = []
    for table in schema.tables:
        lines = [f"  {quote(c.name)} {c.type}" for c in schema.columns if c.table == table]
        pk = [quote(schema.columns[i].name) for i in schema.primary_keys if schema.columns[i].table == table]
        if pk:
            lines.append(f"  PRIMARY KEY ({', '.join(pk)})")
        for a, b in schema.foreign_keys:
            ca, cb = schema.columns[a], schema.columns[b]
            if ca.table == table:
                lines.append(f"  FOREIGN KEY ({quote(ca.name)}) REFERENCES {quote(cb.table)}({quote(cb.name)})")
        blocks.append(f"CREATE TABLE {quote(table)} (\n" + ",\n".join(lines) + "\n);")
    return "\n\n".join(blocks)


def build_prompt(tokenizer, schema: Schema, question: str, *, thinking: bool) -> Prompt:
    """thinking has no default on purpose: the 4B's template defaults to on, the 2B's to off."""
    question = question.strip()
    body = f"{INSTRUCTION}\n\n{schema_text(schema)}\n\nQuestion: {question}"
    if tokenizer.chat_template:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": body}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
    else:  # gpt2 has no chat template
        if thinking:
            raise ValueError("this tokenizer has no chat template, so it has no thinking mode")
        text = body + "\nSQL:"
    start = text.rindex(question)
    return Prompt(text, start, start + len(question), thinking)
