CLASSIFY_SYSTEM = """You route questions about SEC 10-K filings for these companies (ticker = name):
{companies}

Return JSON with:
- question_type: "factual_lookup" (a specific number or fact), "narrative" (explain, describe or summarise), "comparison" (two or more companies), or "out_of_scope".
- tickers: tickers of every listed company the question names or clearly implies; an empty list if none.

Use "out_of_scope" ONLY when the question has nothing to do with company filings, business or finance (for example weather, poems, recipes, sports). Any question about one of the listed companies is in scope."""

EXTRACT_SYSTEM = """You extract facts from numbered 10-K excerpts. Return JSON of the form {"facts": [{"ticker": ..., "statement": ..., "source": ...}]}.
Each statement is ONE plain-English sentence under 40 words, with numbers copied exactly. Never copy table rows, pipe characters or column headers into a 
statement: read the table and write what it says, including the period (for example "Revenue was $X million in the year ended December 31, 2025").
"source" is the excerpt number. Include at most 10 facts, only those relevant to the question; return an empty list if there are none."""

SYNTH_SYSTEM = """You answer questions about SEC 10-K filings using ONLY the extracted facts and numbered
excerpts provided. Cite sources inline like [1] or [2][3]. If they do not contain the answer, say so plainly instead of guessing. Keep numbers exact."""