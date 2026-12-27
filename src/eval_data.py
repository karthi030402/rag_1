"""Hand-labeled golden set for evaluation.

Each expected_page was verified by grepping the book's extracted text for the
sentence that actually defines the concept — not guessed from chapter numbers.

expected_phrase is that same verified defining sentence (or a distinctive
fragment of it), used to check retrieval by CONTENT rather than by page number
alone. Page-number matching is a convenient proxy, not the ground truth itself:
a definition can straddle a page boundary, or a page can be split into several
chunks where only one happens to contain the actual sentence — expected_phrase
catches "the right content was retrieved" even when the page number looks wrong.
Phrases are the book's exact wording (matched case- and whitespace-insensitively).

expected_keywords are terms a correct, grounded LLM answer should mention —
used to score generation quality, separately from retrieval.
Each entry is a GROUP of accepted alternatives: the answer must match every
group, and any one alternative in a group counts ("sequence" OR "ordered
collection"). Alternatives come from the book's own wording (e.g. it calls
list values "elements or sometimes items"), not from model answers.
A plain string is a group with one alternative.

expected_source pins which PDF the expected_page number belongs to. Page
numbers are only unique WITHIN one book — if data/ ever holds more than one
PDF, two different books can both have a "page 31," and a page-only check
would count a match against the wrong book as a hit. Checking source alongside
page is what rules that out.

Each item also has a "type", so results can be broken down:
  - "definition": "What is X?", answered by one defining sentence.
  - "how-why": how to do something, or why something happens.
  - "unanswerable": not covered by any of the books. expected_page/source/phrase
    are None (skipped in retrieval scoring), and the answer passes only if the
    model gives the prompt's fixed reply ("I couldn't find this in the books.")
    instead of answering from general knowledge.
"""

BOOK = "thinkpython2.pdf"
STATS = "thinkstats2.pdf"
BAYES = "thinkbayes.pdf"

# The prompt's fixed reply when the excerpts don't contain the answer.
REFUSAL = [["couldn't find", "could not find"]]

GOLDEN_SET = [
    # ---- Think Python: definitions (the original 9, Entries 5-8) -----------
    {
        "question": "What is a variable in Python?",
        "expected_page": 31,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "a variable is a name that refers to a value",
        "expected_keywords": [["name"], ["value"]],
    },
    {
        "question": "What is a function in Python?",
        "expected_page": 39,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "named sequence of statements",
        "expected_keywords": [["sequence", "series"], ["statements"]],
    },
    {
        "question": "What is recursion?",
        "expected_page": 65,
        "expected_source": BOOK,
        "type": "definition",
        # The book's definition sentence; "calls itself" alone also matches the
        # countdown walkthrough on pp.65-66 and p.162.
        "expected_phrase": "a function that calls itself is recursive",
        "expected_keywords": [["calls itself", "call itself", "calling itself"]],
    },
    {
        "question": "What does a for loop do in Python?",
        # p.52 only introduces section 4.2; the definition is on p.53.
        # (The old phrase "for i in range" was code found in 28 chunks across 3 books.)
        "expected_page": 53,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "a for statement is also called a loop",
        "expected_keywords": [["repeat", "loops back", "each", "every", "again"]],
    },
    {
        "question": "What does a while loop do in Python?",
        # The old phrase "while n > 0" was on p.87 while expected_page said 86.
        "expected_page": 87,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "flow of execution for a while statement",
        "expected_keywords": [
            ["condition"],
            ["repeat", "as long as", "until", "go back", "loops back"],
        ],
    },
    {
        "question": "What is a string in Python?",
        "expected_page": 93,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "a string is a sequence of characters",
        "expected_keywords": [["sequence", "ordered collection"], ["characters"]],
    },
    {
        "question": "What is a list in Python?",
        "expected_page": 111,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "a list is a sequence of values",
        # Book: "The values in a list are called elements or sometimes items."
        "expected_keywords": [
            ["sequence", "ordered collection"],
            ["values", "elements", "items"],
        ],
    },
    {
        "question": "What is a tuple in Python?",
        "expected_page": 137,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "a tuple is a sequence of values",
        # Book glossary: "An immutable sequence of elements"; immutability is
        # "the important difference" from lists, so a definition must say it.
        "expected_keywords": [
            ["sequence", "ordered collection"],
            ["values", "elements"],
            ["immutable"],
        ],
    },
    {
        "question": "What is a dictionary in Python?",
        "expected_page": 125,
        "expected_source": BOOK,
        "type": "definition",
        "expected_phrase": "a dictionary is like a list",
        # Book: "a collection of indices, which are called keys, and a collection of values"
        "expected_keywords": [["key"], ["value"]],
    },

    # ---- Think Python: how / why ------------------------------------------
    {
        "question": "How do you create a tuple with a single element?",
        "expected_page": 137,
        "expected_source": BOOK,
        "type": "how-why",
        "expected_phrase": "to create a tuple with a single element, you have to include a final comma",
        "expected_keywords": [["comma"]],
    },
    {
        "question": "What happens if a recursive function never reaches a base case?",
        "expected_page": 66,
        "expected_source": BOOK,
        "type": "how-why",
        "expected_phrase": "if a recursion never reaches a base case, it goes on making recursive calls forever",
        "expected_keywords": [["infinite recursion", "forever", "never terminates"]],
    },
    {
        "question": "How do you open a file for writing in Python?",
        "expected_page": 159,
        "expected_source": BOOK,
        "type": "how-why",
        "expected_phrase": "to write a file, you have to open it with mode 'w'",
        "expected_keywords": [["'w'", '"w"', "mode w"]],
    },
    {
        "question": "How do you handle an exception in Python?",
        "expected_page": 163,
        "expected_source": BOOK,
        "type": "how-why",
        "expected_phrase": "handling an exception with a try statement is called catching an exception",
        "expected_keywords": [["try"], ["except"]],
    },
    {
        "question": "Why can't a list be used as a dictionary key?",
        "expected_page": 130,
        "expected_source": BOOK,
        "type": "how-why",
        # The book's own "why" sentence (curly apostrophes are normalized).
        "expected_phrase": "that's why keys have to be hashable, and why mutable types like lists aren't",
        "expected_keywords": [["hashable", "unhashable", "hash"], ["mutable", "immutable"]],
    },
    {
        "question": "How do you get the number of characters in a string?",
        "expected_page": 94,
        "expected_source": BOOK,
        "type": "how-why",
        "expected_phrase": "len is a built-in function that returns the number of characters in a string",
        "expected_keywords": [["len"]],
    },
    # ---- Think Stats ---------------------------------------------------------
    {
        "question": "What is variance?",
        "expected_page": 46,
        "expected_source": STATS,
        "type": "definition",
        "expected_phrase": "so variance is the mean squared deviation",
        "expected_keywords": [["squared"], ["deviation", "differences"]],
    },
    {
        "question": "What is Cohen's d?",
        "expected_page": 47,
        "expected_source": STATS,
        "type": "definition",
        "expected_phrase": "cohen's d is a statistic intended to do that",
        # Book: difference between group means divided by the pooled standard deviation.
        "expected_keywords": [["difference"], ["standard deviation"]],
    },
    {
        "question": "What is a cumulative distribution function (CDF)?",
        "expected_page": 68,
        "expected_source": STATS,
        "type": "definition",
        "expected_phrase": "the cdf is the function that maps from a value to its percentile rank",
        "expected_keywords": [["percentile"]],
    },
    {
        "question": "What does correlation measure?",
        "expected_page": 116,
        "expected_source": STATS,
        "type": "definition",
        "expected_phrase": "a correlation is a statistic intended to quantify the strength of the relationship between two variables",
        "expected_keywords": [["relationship"], ["variables"]],
    },
    {
        "question": "What is survival analysis?",
        "expected_page": 215,
        "expected_source": STATS,
        "type": "definition",
        "expected_phrase": "survival analysis is a way to describe how long things last",
        "expected_keywords": [["how long", "duration", "lifetime", "time until", "time before"]],
    },
    {
        "question": "What is the interquartile range?",
        "expected_page": 72,
        "expected_source": STATS,
        "type": "definition",
        "expected_phrase": "interquartile range (iqr), which is a measure of the spread of a distribution",
        "expected_keywords": [["spread"], ["percentile", "quartile", "75th", "25th"]],
    },
    # ---- Think Bayes ---------------------------------------------------------
    {
        "question": "What is Bayes's theorem?",
        "expected_page": 22,
        "expected_source": BAYES,
        "type": "definition",
        "expected_phrase": "and that's bayes's theorem",
        # Book: p(A|B) = p(A) p(B|A) / p(B). Accept the formula in either variable naming.
        "expected_keywords": [["p(a|b)", "p(a | b)", "p(h|d)", "p(h | d)"]],
    },
    {
        "question": "What is the diachronic interpretation of Bayes's theorem?",
        "expected_page": 23,
        "expected_source": BAYES,
        "type": "definition",
        "expected_phrase": "this way of thinking about bayes's theorem is called the diachronic interpretation",
        "expected_keywords": [["update"], ["hypothesis", "hypotheses"], ["data"]],
    },
    {
        "question": "What is a prior distribution?",
        "expected_page": 30,
        "expected_source": BAYES,
        "type": "definition",
        "expected_phrase": "is called (wait for it) the prior distribution",
        "expected_keywords": [["hypothesis", "hypotheses"]],
    },
    {
        "question": "What is a joint distribution?",
        "expected_page": 118,
        "expected_source": BAYES,
        "type": "definition",
        "expected_phrase": "it is called a joint distribution",
        "expected_keywords": [["variables"], ["together", "jointly", "tuple"]],
    },
    {
        "question": "Why compute likelihoods under a log transform instead of multiplying them?",
        "expected_page": 130,
        "expected_source": BAYES,
        "type": "how-why",
        "expected_phrase": "which is called underflow",
        # The reason (underflow) is in the chunk BEFORE the fix ("add up log likelihoods").
        "expected_keywords": [["underflow", "rounded down to zero", "too small", "very small", "small values"]],
    },
    # ---- Not in any of the books: the answer must be the fixed refusal ------
    # Checked: "PyTorch", "neural network", "Django", "Canberra" appear in none of the 3 PDFs.
    {
        "question": "How do I train a neural network with PyTorch?",
        "expected_page": None,
        "expected_source": None,
        "type": "unanswerable",
        "expected_phrase": None,
        "expected_keywords": REFUSAL,
    },
    {
        "question": "How do I build a web application with Django?",
        "expected_page": None,
        "expected_source": None,
        "type": "unanswerable",
        "expected_phrase": None,
        "expected_keywords": REFUSAL,
    },
    {
        "question": "What is the capital of Australia?",
        "expected_page": None,
        "expected_source": None,
        "type": "unanswerable",
        "expected_phrase": None,
        "expected_keywords": REFUSAL,
    },
]
