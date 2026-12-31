"""A program for test_exact.py: python exact.py MOMENT. It dies before or after the writing of a tool with db=."""

import os
import sqlite3
import sys

from surefoot import Agent, tool
from surefoot.testing import Scripted, call

MOMENT = sys.argv[1] if len(sys.argv) > 1 else ""


class Dying(sqlite3.Connection):
    """A connection that takes the program with it."""

    def commit(self):
        done = self.execute("select count(*) from surefoot_done").fetchone()[0] if MOMENT else 0
        if done and MOMENT == "before":
            os._exit(9)
        super().commit()
        if done and MOMENT == "after":
            os._exit(9)


def connect():
    db = sqlite3.connect("shop.db", factory=Dying)
    db.execute("create table if not exists orders (item text)")
    return db


@tool(ask=False, db=connect)
def order(db, item: str) -> dict:
    """Order something."""
    db.execute("insert into orders values (?)", (item,))
    return {"number": db.execute("select count(*) from orders").fetchone()[0]}


agent = Agent(name="shop", tools=[order], durable=True,
              model=Scripted(lambda r: r.messages[-1]["text"] if r.messages[-1]["role"] == "tool"
                             else call("order", item="tea")))  # fmt: skip
agent.models[0].answers *= 9

if __name__ == "__main__":
    print(agent.run("Go").text)
