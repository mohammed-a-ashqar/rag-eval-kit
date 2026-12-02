# API rate limits
The public API allows 100 requests per minute on Starter, 1,000 requests per minute on Team, and custom limits on Enterprise. When the limit is exceeded the API returns HTTP 429 with a Retry-After header in seconds. Clients should retry with exponential backoff.
