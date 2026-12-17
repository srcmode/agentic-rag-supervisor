"""Replace one supervisor node while keeping the rest of the graph.

Run it from the repository root with python examples/custom_node.py
The custom answer node receives the same state object as the built in
answer agent and returns that state with a draft attached.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import build


def counted_answer(state):
    passages = state.passages
    if not passages:
        state.draft = "I do not have supporting passages for that question."
        return state
    joined = " ".join(passage.text for passage in passages)
    state.draft = joined + " Sources used " + str(len(passages)) + "."
    return state


def main():
    supervisor = build(nodes={"answer": counted_answer})
    state = supervisor.run("What does the refund policy say about opened items?")
    print("Route", state.route)
    print("Visited", " ".join(state.visited))
    print("Answer", state.draft)


if __name__ == "__main__":
    main()
