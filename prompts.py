def get_prompt(method, query, top_passages_str, **kwargs):
    """Return the appropriate user prompt based on the expansion method."""  
    # Keep these defaults aligned with the query rewrite settings.
    max_count = kwargs.get('max_count', 5)
    max_len = kwargs.get('max_len', 1024) 

    user_prompts = {
    "refinement_json": f"""Given the query: "{query}"
And the following retrieved passages:
{top_passages_str}

Task: Predict keywords that would appear in a perfect answer document.
1. Imagine the ideal document answering this query.
2. List technical terms, entities, or phrases likely to appear in it.
3. Add 1-2 synonyms for each key term.
4. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["extracted_word1", "extracted_word2", "extracted_word3"]
}}
""",
    "expansion_json": f"""Given a question \"{query}\" and its possible answering passages (most of these passages are wrong) enumerated as:
{top_passages_str}

please write a correct answering passage. Use your own knowledge, not just the example passages!
"""

    }

    return user_prompts.get(method, user_prompts["expansion_json"])