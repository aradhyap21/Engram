import os
from dotenv import load_dotenv

import tempfile

# Use a fresh SQLite file, never your database: set these *before* importing
# the backend. load_dotenv does not override variables that are already set
# (even to ""), so .env cannot undo this.
for _var in ("DATABASE_URL", "SUPABASE_URL", "SUPABASE_KEY"):
    os.environ[_var] = ""
os.environ["ENGRAM_SQLITE_PATH"] = os.path.join(tempfile.mkdtemp(prefix="engram-it-"), "engram.db")
load_dotenv()

from backend.main import store_memory, MemoryRequest
from backend.memory import get_all_nodes

def main():
    # Step 1: Insert first mention
    print("Ingesting Fact 1...")
    req1 = MemoryRequest(text="William Henry Gates III founded Microsoft in 1975.")
    res1 = store_memory(req1)
    print("Fact 1 Response:", res1)
    
    # Check nodes
    nodes = get_all_nodes()
    print("Nodes after Fact 1:")
    for n in nodes:
        print(f" - [{n['id']}] {n['content']} (canonical: {n.get('canonical_name')}, aliases: {n.get('aliases')})")
    
    # Step 2: Insert second mention (alias)
    print("\nIngesting Fact 2...")
    req2 = MemoryRequest(text="Bill Gates stepped down as Microsoft board chairman in 2014.")
    res2 = store_memory(req2)
    print("Fact 2 Response:", res2)

    # Check nodes again
    nodes = get_all_nodes()
    print("\nNodes after Fact 2:")
    for n in nodes:
        print(f" - [{n['id']}] {n['content']} (canonical: {n.get('canonical_name')}, aliases: {n.get('aliases')})")

    # The count of nodes containing 'Gates' or 'William' should be 1 if merged, >1 if not merged.
    gates_nodes = [n for n in nodes if "Gates" in n['content'] or "William" in n['content'] or (n.get('canonical_name') and "Gates" in n.get('canonical_name'))]
    print(f"\nNumber of 'Gates' entity nodes: {len(gates_nodes)} (Expected 1 if MERGE worked)")
    if len(gates_nodes) == 1:
        print("MERGE SUCCESS!")
    else:
        print("MERGE FAILED: Multiple nodes found for the same entity.")

if __name__ == "__main__":
    main()
