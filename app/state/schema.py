from typing import TypedDict, Optional

class AgentState(TypedDict):
    query: str
    domain: Optional[str]
    response: Optional[str]
