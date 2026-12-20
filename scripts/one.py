import sys
import traceback

from secrag.agent.graph import GRAPH

try:
    print(GRAPH.invoke({"question": sys.argv[1]})["answer"])
except Exception:
    traceback.print_exc()