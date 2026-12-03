Released node agents, frozen: each file is `node_agent/llama_serve_node.py` exactly as it was released under that
version. Never edit them. `tests/unit/test_agent_contract.py` runs the current coordinator against every one of them
(docs/contracts/agent.md) and refuses a change to the current agent that doesn't raise its VERSION.
