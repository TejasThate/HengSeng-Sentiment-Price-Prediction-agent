# Security & Privacy Hygiene (`N-05`)

1. **No Secrets in Git:** `.env` and API keys (`APIFY_TOKEN`, `EXA_API_KEY`, `TAVILY_API_KEY`, LLM keys) are excluded via `.gitignore`. Only `.env.example` is tracked.
2. **Submission Token Handling:** Send scoped, spend-capped, revocable tokens privately in the submission email—never commit them to Git history.
3. **Public Content Only:** Only scrape public, unauthenticated endpoints (LIHKG public threads, Naver public stock boards, public `t.me/s/<channel>` previews, Exa news search). Never bypass authentication, paywalls, or anti-bot gates.
4. **Author Anonymization:** All social `author_hash` values are salted SHA-256/SHA-1 hashes; raw scraped text (`data/raw/`) and database files (`data/*.duckdb`) are git-ignored.
5. **Untrusted Input Isolation:** Social posts and news snippets are treated strictly as untrusted data during downstream LLM sentiment classification.
