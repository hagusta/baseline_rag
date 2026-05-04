INITIAL_PLAN_PROMPT = """Given the user's question, extract entities and construct a search query.

User Question: {human_prompt}

Extract entities (person, event, location, organization, concept) and construct a search query string.

Return a JSON object with:
- query_string: the search query to use for retrieval
- entities: list of extracted entities with name, type, and confidence
- knowledge_gap: what information might still be missing (or null if question is fully covered by one query)
- confidence: confidence score (0.0-1.0) that this query will answer the question
"""

ITERATIVE_PLAN_PROMPT = """Given the context retrieved so far, identify what's missing and plan the next retrieval.

User Question: {human_prompt}

Current Knowledge Graph:
{knowledge_graph}

Previously Retrieved Contexts (summaries):
{contexts_summary}

Identify knowledge gaps and construct a new search query to fill them.

Return a JSON object with:
- query_string: the search query to use for next retrieval
- entities: list of new entities found
- knowledge_gap: what information is still missing (or null if satisfied)
- confidence: confidence score (0.0-1.0) that the question can now be answered
"""

VALIDATE_PROMPT = """Judge if this context is relevant to answering the user's question.

User Question: {human_prompt}

Current Knowledge Graph:
{knowledge_graph}

Context to Evaluate:
{context}

Return a JSON object with:
- is_relevant: boolean indicating if the context is relevant
- reason: brief explanation of why it is or isn't relevant
- relevance_score: relevance score (0.0-1.0)
"""
