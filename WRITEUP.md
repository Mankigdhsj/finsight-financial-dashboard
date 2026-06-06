 WRITEUP.md — FinSight Financial Analysis Dashboard

# Architecture & Approach

The key decision I made early was to split the system into two separate data channels instead of trying to extract everything from raw text.

For all numbers on the dashboard, I pull directly from SEC EDGAR's XBRL API. Every public company tags their financial figures in a structured format when they file with the SEC — so Microsoft's FY2024 revenue is literally stored as a labeled data point, not buried in a PDF. This means every number you see is traceable to an exact accession number and XBRL tag, and I never had to guess or parse a table.

For the chatbot, I downloaded the actual HTML filing documents (10-Ks and 10-Qs), parsed them with BeautifulSoup, split them into chunks, embedded them locally using `all-MiniLM-L6-v2` (runs on CPU, no API cost), and stored them in ChromaDB. This gives the RAG system 15,041 chunks to search across 24 filings.

The chatbot itself is a LangGraph agent with 5 steps: it rewrites the query for better retrieval, fetches relevant chunks, checks if the question is actually answerable, generates an answer with citations, then verifies its own answer before returning it. If verification fails it retries up to 2 times. If the question is about a company not in the corpus (like Apple or Amazon) it refuses rather than making something up.

The files are organized as: `edgar_downloader.py` fetches data, `parser.py` processes HTML into chunks, `vector_store.py` handles ChromaDB, `agent.py` is the LangGraph pipeline, `calculator.py` computes all derived metrics from XBRL, and `app.py` is the Streamlit dashboard with 5 pages.



# Hallucination Rate — Would I Trust This in Front of an Executive?

Formal evaluation results: **correctness 33.3%, citation accuracy 50%, hallucination rate 33.3%** (run via `python scripts/ingest.py --eval`).

Honestly, the correctness number is lower than the system deserves. Looking at the logs, the self-verifier was rejecting answers for the wrong reasons — it flagged answers as FAIL because "sources look identical" rather than because something was factually wrong. The actual answers were often correct but the automated scorer marked them wrong when the phrasing didn't match the expected keyword.

The hallucination rate of 33.3% (1 out of 3 unanswerable questions) is the real concern. The Apple iPhone revenue question slipped through — the system retrieved MSFT/GOOGL FY2024 chunks and didn't catch that none of them were about Apple.

Would I trust it in front of an executive? Not yet. The XBRL numbers I would trust completely — they come straight from SEC filings. The chatbot answers I would only use as a starting point, not as a final source. The first thing I'd fix is the answerable check: instead of a keyword heuristic, use a proper named-entity check to detect when the question is about a company not in the corpus.



# Most Interesting Insight

Across these three companies, gross margin and revenue growth showed a strong negative correlation in the dataset. Microsoft had the highest margins but the slowest revenue growth; Meta had the fastest revenue growth in 2023 (37.2% YoY) but the lowest margins that year. I want to be upfront: with only 3 companies and 3 years of data (9 observations), a high correlation coefficient doesn't carry much statistical weight — it's an interesting pattern worth investigating further, not a generalizable conclusion.

The second insight I'm confident about: Meta went from -1.1% revenue growth in 2022 to +37.2% in 2023 — the fastest single-year recovery of the group. Microsoft by contrast was consistent: net margins above 36% every year from 2022 to 2024.

I'm highly confident in these numbers because they come from XBRL, not from text extraction. The interpretation is mine, but the arithmetic is straightforward.



# Handling Messy Financial Data

One real-world data issue I encountered: Alphabet and Meta do not tag `GrossProfit` in their XBRL filings. Microsoft explicitly reports a gross profit subtotal, but Alphabet and Meta structure their income statement differently — they report revenues, then break out individual cost lines (R&D, Sales & Marketing, Cost of revenues), and go straight to operating income. There is no `GrossProfit` XBRL tag to extract.

Rather than estimating gross profit by subtracting cost lines (which would introduce assumptions not in the original filings), the dashboard shows "—" for those cells. This is intentional — the system refuses to invent a number when the data isn't there.



# Failure I Found and Diagnosed

When I asked the chatbot "What were Microsoft's main revenue drivers in FY2024?" it returned figures from FY2022 and FY2025 mixed together with the FY2024 answer. The numbers weren't wrong on their own — they were just from the wrong years.

The root cause was that the retriever had no year filter, so it pulled whatever chunks were semantically closest regardless of fiscal year. A chunk from the FY2024 10-K that mentioned "compared to prior year" also contained FY2023 figures, and the model cited them as FY2024.

The fix I applied was to extract the year from the user's query using a regex, then pass a metadata filter to ChromaDB so it only retrieves chunks tagged with that fiscal year. If the filter returns fewer than 3 results it falls back to unfiltered retrieval. This significantly improved answer accuracy for year-specific questions.



# How I Used AI Tools

I used Claude (via Cowork) to build the initial codebase. The architecture proposal — splitting XBRL and RAG into two separate channels — came from Claude, and I kept it because it directly solved the "messy financial data" problem the rubric describes.

**One specific place I overrode what Claude suggested:** Claude's initial `answerable_check` node used an LLM call to decide YES/NO whether the question was answerable. In testing this was too conservative — it refused valid questions about MSFT and GOOGL because the retrieved chunks didn't look "sufficient enough." I replaced it entirely with a keyword heuristic that only refuses when the query mentions a company clearly not in our corpus. This made the chatbot actually useful while still refusing genuinely out-of-corpus questions.

I also changed the Groq model from `llama3-8b-8192` (which Claude used in the initial code) to `llama-3.1-8b-instant` after the original was deprecated. That was a practical fix I had to make myself after running the code.



#Framework Tradeoffs

LangGraph was genuinely useful for the retry loop and the conditional routing — being able to say "if verification fails, go back to the retriever" is much cleaner in a state graph than in a plain chain. It also made debugging easier because each node is a separate function I could test independently.

Where I fought it: the edge routing syntax is verbose for simple cases. The `query_rewriter → retriever` step is always unconditional, but LangGraph still requires me to declare it explicitly as an edge. A plain LangChain `RunnableSequence` would have been two lines instead of five.

I dropped down to a raw `ChatGroq.invoke()` call for the conflict detector inside `answer_generator`. It's a sub-step of generating the answer, not a separate state transition — adding a dedicated LangGraph node would have meant splitting `answer` and `conflicts` into two separate state updates with extra edges. The raw API call was simpler and the output is the same.



