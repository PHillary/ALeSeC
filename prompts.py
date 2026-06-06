def get_prompt(method, query, top_passages_str, **kwargs):
    """Return the appropriate user prompt based on the expansion method."""  
    # (注意：这个函数目前在 hybird.py 中没有被调用，但您可以按需修改)
    
    # (为保持一致，我们也更新这里)
    max_count = kwargs.get('max_count', 5)
    max_len = kwargs.get('max_len', 1024) 

    user_prompts = {
    "thinkqe": f"""Given a question \"{query}\" and its possible answering passages (most of these passages are wrong) enumerated as:
{top_passages_str}

please write a correct answering passage. Use your own knowledge, not just the example passages!\nThe answer should not exceed {max_len} words.\n""",

    "expansion": f"""Given a query: \"{query}\"
And the following passages (which may or may not be relevant):
{top_passages_str}

Your task is to expand this query. Based on your own knowledge and the context from the passages, generate a detailed, descriptive paragraph that answers the query.
The total length should not exceed {max_len} words.

Expanded Query:
""",

    "refinement": f"""Given an original query: \"{query}\"
And the following passages:
{top_passages_str}

Analyze the passages and use your own knowledge to identify the most critical keywords or key-phrases relevant to the original query.
Extract exactly {max_count} distinct groups of keywords.
If fewer than {max_count} groups can be extracted from the passages, use your own understanding and knowledge of the query to supplement them with appropriate synonyms or semantically related expressions.
Combine these keywords into a single line.

Keywords:
""",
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

    return user_prompts.get(method, user_prompts["thinkqe"])

# 在原文件基础上增加以下函数

bright_aops = """A document is relevant if it uses the same class of functions and shares **any** overlapping techniques. Score the document below. The answer should be 'Relevance score: X.' where X is a number from 0-10.
0 means completely irrelevant, 10 means highly relevant and completely addresses the query. Don't output anything else.
We want to find different but similar math problems to the following problem:
<start_query>
{}
<end_query>

Document: 
<start_document>
{}
<end_document>
"""

bright_theoremqa_questions = """We want to find a document which uses the same mathematical process as this one: 
<start_query>
{}
<end_query>

A document is relevant if it uses the same mathematical process as the query. Score the document below. The answer should be 'Relevance score: X.' where X is a number from 0-10.
0 means completely irrelevant, 10 means highly relevant and completely addresses the query. Don't output anything else.

Document: 
<start_document>
{}
<end_document>
"""

bright_leetcode = """I am looking to find different problems that share similar data structures
(of any kind) or algorithms (e.g. DFS, DP, sorting, traversals, etc.). I am looking for problems that share one or both of these similarities to this:
<start_query>
{}
<end_query>

Does the passage below share any similarities? e.g. if there was a textbook on leetcode problems, this would be in the same book even though it could be in a different chapter.
Please rate the passage above. The answer should be 'Relevance score: X.' where X is a number from 0-10. 0 means completely irrelevant, 10 means highly relevant and completely addresses the query. Don't output anything else.

Passage: 
<start_document>
{}
<end_document>
"""

bright_pony = """I will use the programming language pony. 
Problem: 
<start_query>
{}
<end_query>

But to solve the problem above, I need to know things about pony. A passage is relevant if it contains docs that match any part (even basic parts) of the code I will have to write for the above program.
Please rate the passage below. The answer should be 'Relevance score: X.' where X is a number from 0-10. 0 means completely irrelevant, 10 means highly relevant and completely addresses the query. Don't output anything else.

Passage: 
<start_document>
{}
<end_document>
"""

bright_theoremqa_theorems = """"We want to find a document which uses the same mathematical process as this one: 
<start_query>
{}
<end_query>

A document is relevant if it uses the same mathematical process as the query. Score the document below. The answer should be 'Relevance score: X.' where X is a number from 0-10.
0 means completely irrelevant, 10 means highly relevant and completely addresses the query. Don't output anything else.

Document: 
<start_document>
{}
<end_document>
"""

bright_general = """A document is relevant if it contains information that helps answer or address the query.
A document is not relevant if it doesn't contain information that helps answer the query, even if it mentions similar topics.
Is the document below relevant to answering the query below?
The answer should be 'Relevance score: X.' where X is a number from 0-10. 0 means completely irrelevant, 10 means highly relevant and completely addresses the query. Don't output anything else.

Here is the query:
<start_query>
{}
<end_query>

Here is the document:
<start_document>
{}
<end_document>
"""

bright_aops_list = """You are a helpful document ranking assistant.
Your goal is to sort the following documents by how relevant they are to the query.

Relevance means: a document is relevant if it uses the same class of functions and shares any overlapping techniques.

Output **only** a JSON list of document IDs in order of decreasing relevance. 
The first ID must correspond to the most relevant document.

Here is the query:
<start_query>
{}
<end_query>

Here are the documents:
<start_document>
{}
<end_document>
"""

bright_theoremqa_questions_list = """You are a helpful document ranking assistant.
Your goal is to sort the following documents by how relevant they are to the query.

Relevance means: a document is relevant if it uses the same mathematical process as the query.

Output **only** a JSON list of document IDs in order of decreasing relevance. 
The first ID must correspond to the most relevant document.

Here is the query:
<start_query>
{}
<end_query>

Here are the documents:
<start_document>
{}
<end_document>
"""

bright_leetcode_list = """You are a helpful document ranking assistant.
Your goal is to sort the following documents by how relevant they are to the query.

Relevance means: a document is relevant if it shares similar data structures or algorithms (e.g., DFS, DP, sorting, traversals) with the query.

Output **only** a JSON list of document IDs in order of decreasing relevance. 
The first ID must correspond to the most relevant document.

Here is the query:
<start_query>
{}
<end_query>

Here are the documents:
<start_document>
{}
<end_document>
"""

bright_pony_list = """You are a helpful document ranking assistant.
Your goal is to sort the following documents by how relevant they are to the query.

Relevance means: a document is relevant if it contains any information needed to solve the given Pony program.

Output **only** a JSON list of document IDs in order of decreasing relevance. 
The first ID must correspond to the most relevant document.

Here is the query:
<start_query>
{}
<end_query>

Here are the documents:
<start_document>
{}
<end_document>
"""

bright_theoremqa_theorems_list = """You are a helpful document ranking assistant.
Your goal is to sort the following documents by how relevant they are to the query.

Relevance means: a document is relevant if it uses the same mathematical process as the query.

Output **only** a JSON list of document IDs in order of decreasing relevance. 
The first ID must correspond to the most relevant document.

Here is the query:
<start_query>
{}
<end_query>

Here are the documents:
<start_document>
{}
<end_document>
"""

bright_general_list = """You are a document ranking assistant.  
Your goal is to sort the following documents by how relevant they are to answering the given query.

Relevance means: a document is relevant if it helps answer or directly supports the query.  
A document is *not* relevant if it only mentions similar concepts but does not help answer the question.

Please output **only one JSON array** containing document IDs **sorted from most relevant to least relevant**.  
No explanations, comments, or text outside the JSON array.

For example:
["doc7", "doc2", "doc5", ...]

Output the document IDs sorted from most relevant to least relevant (highest relevance first).


Here is the query:
<start_query>
{}
<end_query>

Here are the documents:
<start_document>
{}
<end_document>
"""

RERANK_PROMPT_TEMPLATES = {
    "aops": bright_aops,
    "theoremqa_questions": bright_theoremqa_questions,
    "leetcode": bright_leetcode,
    "pony": bright_pony,
    "theoremqa_theorems": bright_theoremqa_theorems,
}

def get_rerank_prompt(dataset, query, doc):
    """
    构造 Listwise Reranking 的 Prompt
    docs: list of (docid, content) tuples
    """
    template = RERANK_PROMPT_TEMPLATES.get(dataset, bright_general)
    
    # 2. 格式化 Prompt
    # 所有的 bright_* 模板都包含两个占位符：query 和 document
    try:
        prompt = template.format(query, doc)
    except Exception as e:
        print(f"[Error] Failed to format prompt for dataset {dataset}: {e}")
        # 降级处理，使用简单拼接
        prompt = f"Query: {query}\n\nDocument: {doc}\n\nRelevance score (0-10):"
        
    return prompt


def get_prompt_topic(method, query, top_passages_str, max_len, **kwargs):
    """Return the appropriate user prompt based on the expansion method."""  
    user_prompts = {
        "thinkqe": f"""Given a question \"{query}\" and its possible answering passages listed below:
{top_passages_str}

Please reflect on your own knowledge based on the information from these passages, and answer this question in English. 
Your answer should not exceed {max_len} words.
"""
    }

    return user_prompts[method]

def get_prompt_summary(topic_passages_str):
    return f"""
        Here are several documents from one topic:\n{topic_passages_str}\n
        Please write a concise summary of up to 500 words, capturing as fully as possible the main ideas, key points, and important details mentioned in these documents.\n
"""

def get_prompt_subquestion(query, top_passages_str):
    """Return the appropriate user prompt based on the expansion method."""  
    return f"""You will be given a query and several topics.
Each topic includes a list of keywords and one representative document.

Your task is to extract the parts of the original query that are relevant to each topic, and rewrite them into new, topic-specific sub-queries.

Return the results in JSON format, where each key is the topic ID and each value is the rewritten sub-query.Each sub-query should be no more than 200 words.

For example:

{"1": "sub-query about topic 1", "2": "sub-query about topic 2"}
Now, here is the input:
<query> {query}
<topics> {top_passages_str}
"""

'''
    You must strictly output the result in valid JSON format, with the following schema:

{{
    "thinking": "...",
    "answer": "..."
}}

Do not include any extra text, explanations, or formatting. Only return a JSON object.
'''

# prompts.py (追加到文件末尾)

def get_experiment_prompt(strategy, query, context_passages="", max_len=1024):
    """
    根据实验策略生成对应的 Prompt，强制要求 JSON 输出。
    """
    
    # 策略 0: 基础关键词提取 (Basic)
    if strategy == "basic":
        return f"""Given the query: "{query}"

Task: Extract the core keywords from this query.
1. Remove stopwords, question words, and filler text.
2. Do NOT add new words.
3. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["keyword1", "keyword2", "keyword3"]
}}
"""

    # 策略 1: 近义词扩展 (Synonym)
    elif strategy == "synonym":
        return f"""Given the query: "{query}"

Task: Extract core keywords and expand them with high-quality synonyms.
1. Identify key terms.
2. Add 1-2 synonyms for each key term.
3. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["keyword1", "synonym1", "keyword2", "synonym2"]
}}
"""

    # 策略 2: 预测性扩展 (Predictive)
    elif strategy == "predictive":
        return f"""Given the query: "{query}"

Task: Predict keywords that would appear in a perfect answer document.
1. Imagine the ideal document answering this query.
2. List technical terms, entities, or phrases likely to appear in it.
3. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["predicted_term1", "predicted_term2", "predicted_term3"]
}}
"""

    # 策略 3: 加权关键词 (Weighted) - 0-10 权重
    elif strategy == "weighted":
        return f"""Given the query: "{query}"

Task: Extract keywords and assign a relevance weight (0-10).
1. Identify important keywords.
2. Assign an integer score from 0 to 10 (10 = most critical).
3. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "weights": {{
        "critical_term": 10,
        "secondary_term": 5,
        "minor_term": 1
    }}
}}
"""

    # 策略 4 & 5: 反馈检索 (Feedback)
    elif strategy in ["feedback_sparse", "feedback_dense"]:
        return f"""Given the query: "{query}"
And the following retrieved passages:
{context_passages}

Task: Extract the most critical keywords from these passages that answer the query.
1. Analyze the passages.
2. Select 10-15 top keywords/phrases.
3. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["extracted_word1", "extracted_word2", "extracted_word3"]
}}
"""
    elif strategy == "feedback_sparse_predictive":
        return f"""Given the query: "{query}"
And the following retrieved passages:
{context_passages}

Task: Predict keywords that would appear in a perfect answer document.
1. Imagine the ideal document answering this query.
2. List technical terms, entities, or phrases likely to appear in it.
3. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["extracted_word1", "extracted_word2", "extracted_word3"]
}}
"""
    elif strategy == "feedback_sparse_predictive_synonym":
        return f"""Given the query: "{query}"
And the following retrieved passages:
{context_passages}

Task: Predict keywords that would appear in a perfect answer document.
1. Imagine the ideal document answering this query.
2. List technical terms, entities, or phrases likely to appear in it.
3. Add 1-2 synonyms for each key term.
4. Output strictly valid JSON.

Return *only* a valid JSON object string:
{{
    "keywords": ["extracted_word1", "extracted_word2", "extracted_word3"]
}}
"""
    return f"Query: {query}"