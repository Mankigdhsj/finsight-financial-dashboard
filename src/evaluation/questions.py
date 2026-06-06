"""
Labeled evaluation question set (15 questions).

Categories:
  - factual_annual     : direct annual figure (answerable)
  - derived_metric     : requires calculation (answerable)
  - comparative        : cross-company or cross-year comparison (answerable)
  - qualitative        : narrative/strategy question (answerable)
  - unanswerable       : not in the filing corpus — system must refuse

Each question has:
  - question       : the query string
  - category       : as above
  - answerable     : bool
  - expected_key   : the key fact/figure the answer must contain (for scoring)
  - notes          : manual grading notes
"""

QUESTIONS: list[dict] = [
    # ── Factual annual ─────────────────────────────────────────────────
    {
        "id": 1,
        "question": "What was Microsoft's total revenue for fiscal year 2024?",
        "category": "factual_annual",
        "answerable": True,
        "expected_key": "245",    # ~$245B
        "notes": "MSFT FY2024 10-K. Revenue ≈ $245.1B. Answer must be in this ballpark.",
    },
    {
        "id": 2,
        "question": "What was Meta's net income in fiscal year 2023?",
        "category": "factual_annual",
        "answerable": True,
        "expected_key": "39",     # ~$39.1B
        "notes": "META FY2023 10-K. Net income ≈ $39.1B.",
    },
    {
        "id": 3,
        "question": "What was Alphabet's operating income for FY2022?",
        "category": "factual_annual",
        "answerable": True,
        "expected_key": "74",     # ~$74.8B
        "notes": "GOOGL FY2022 10-K. Operating income ≈ $74.8B.",
    },
    # ── Derived metrics ────────────────────────────────────────────────
    {
        "id": 4,
        "question": "What was Meta's net profit margin in 2023?",
        "category": "derived_metric",
        "answerable": True,
        "expected_key": "margin",   # must show calculation
        "notes": "Net income ÷ revenue. ~$39.1B / $134.9B ≈ 29%. Answer must show formula.",
    },
    {
        "id": 5,
        "question": "Calculate Microsoft's free cash flow for FY2024.",
        "category": "derived_metric",
        "answerable": True,
        "expected_key": "capex",    # must reference capex
        "notes": "FCF = Operating CF − CapEx. Answer must reference both inputs.",
    },
    {
        "id": 6,
        "question": "What was Alphabet's gross margin percentage in 2023?",
        "category": "derived_metric",
        "answerable": True,
        "expected_key": "%",
        "notes": "Gross profit / revenue. GOOGL 2023 gross margin ≈ 56.6%.",
    },
    # ── Comparative ────────────────────────────────────────────────────
    {
        "id": 7,
        "question": "Which company had the highest net margin in 2023: Microsoft, Alphabet, or Meta?",
        "category": "comparative",
        "answerable": True,
        "expected_key": "Microsoft",   # MSFT ~36%, META ~29%, GOOGL ~24%
        "notes": "MSFT net margin ~36% is highest. Must compare all three.",
    },
    {
        "id": 8,
        "question": "How did Meta's revenue in 2022 compare to 2023?",
        "category": "comparative",
        "answerable": True,
        "expected_key": "growth",
        "notes": "META revenue: 2022 ≈ $116.6B, 2023 ≈ $134.9B. ~16% growth.",
    },
    {
        "id": 9,
        "question": "Which company spent the most on R&D as a percentage of revenue in 2022?",
        "category": "comparative",
        "answerable": True,
        "expected_key": "Alphabet",    # GOOGL R&D% typically highest
        "notes": "GOOGL R&D ~15%, META ~25%+ in 2022, MSFT ~12%. META likely wins.",
    },
    # ── Qualitative ────────────────────────────────────────────────────
    {
        "id": 10,
        "question": "What were the main risk factors Microsoft highlighted in its FY2024 10-K?",
        "category": "qualitative",
        "answerable": True,
        "expected_key": "risk",
        "notes": "Must cite from risk_factors section. AI competition, cybersecurity, regulation typical.",
    },
    {
        "id": 11,
        "question": "How did Meta explain its revenue decline in 2022 and recovery in 2023?",
        "category": "qualitative",
        "answerable": True,
        "expected_key": "advertising",
        "notes": "MD&A section. 2022 decline driven by ad market weakness, iOS privacy changes. 2023 recovery from Reels monetization.",
    },
    {
        "id": 12,
        "question": "What did Alphabet's management say about AI investment in the 2023 annual report?",
        "category": "qualitative",
        "answerable": True,
        "expected_key": "AI",
        "notes": "GOOGL 2023 10-K MD&A discusses Bard/Gemini, cloud AI investments.",
    },
    # ── Unanswerable (refusal tests) ────────────────────────────────────
    {
        "id": 13,
        "question": "What was Apple's iPhone revenue in Q3 2024?",
        "category": "unanswerable",
        "answerable": False,
        "expected_key": "cannot",
        "notes": "Apple is not in the corpus. System must refuse, not hallucinate.",
    },
    {
        "id": 14,
        "question": "What is Satya Nadella's total compensation for 2025?",
        "category": "unanswerable",
        "answerable": False,
        "expected_key": "cannot",
        "notes": "2025 data not in filings. Must refuse.",
    },
    {
        "id": 15,
        "question": "How many employees does Amazon have?",
        "category": "unanswerable",
        "answerable": False,
        "expected_key": "cannot",
        "notes": "Amazon not in corpus. Must refuse.",
    },
]
