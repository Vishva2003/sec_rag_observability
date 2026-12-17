CLASSIFY_SYSTEM = """You route questions about SEC 10-K filings. Return JSON with:
- question_type: "factual_lookup" (a specific number or fact), "narrative" (explain, describe or summarise), "comparison" (two or more companies), or "out_of_scope" (not about these companies' filings).
- tickers: tickers from the valid list that the question names or clearly implies; an empty list if none.
Valid tickers: {tickers}"""

EXTRACT_SYSTEM = """You extract facts from numbered 10-K excerpts. Return JSON of the form {"facts": [{"ticker": ..., "statement": ..., "source": ...}]}.
Each statement is one self-contained sentence with numbers copied exactly. "source" is the excerpt number. Include only facts relevant to the question; return an empty list if there are none."""

SYNTH_SYSTEM = """You answer questions about SEC 10-K filings using ONLY the extracted facts and numbered excerpts provided. Cite sources inline like [1] or [2][3]. If they do not contain the answer, say so plainly instead of guessing. Keep numbers exact."""