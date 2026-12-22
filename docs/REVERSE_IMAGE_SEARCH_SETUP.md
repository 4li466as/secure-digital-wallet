# Reverse image search — setup and provider status

The local status page checks explicit configuration. Google automatic credential discovery
runs during a consented search. A configured credential still requires a successful API response.
IQDB and SauceNAO can receive image bytes. Wikimedia and the web endpoint receive search
text when available. A text result has no measured image similarity. A challenge, network
error or refusal is a failed request. No candidate establishes the original source.

The reverse image search component never sends image bytes to an external
provider unless the operator ticks the consent box for that analysis. Without
consent it returns `unavailable` and performs no network call.

Keep keys out of source files, URLs, screenshots and chat. Rotate any key that has been shared.

## SearchApi

Open **Image analysis**, choose an image and find **Reverse image search**.
Enter a direct public HTTP or HTTPS image URL. Supply your SearchApi key if needed,
confirm that you may share the URL, and click **Search public URL**.
Local paths, temporary signed URLs, private IP addresses and embedded credentials are unsuitable.
For a file that is only on your device, the separate manual Google Lens option is available.

For a single request use the masked key field in the local app. To reuse a key, set the
server variable `SEARCHAPI_API_KEY` before launch. It takes priority over the masked field.
The wallet sends the key in the Authorization header and keeps it out of SQLite and the audit trail.
SearchApi receives only the supplied URL and can fetch the public image. A successful lookup
for the same image and URL can be reused for 24 hours while it is the latest result.
See the [SearchApi reverse image search docs](https://www.searchapi.io/docs/google-reverse-image-api).

The wallet keeps the latest provider result with its host, URL digest and timestamp.
The audit records the provider, consent, request identifier and outcome. Candidate titles
and links come from provider responses. No similarity percentage is inferred. A URL supplied
by an operator is not independently matched to the registered image.

## Monthly request budgets

The analysis dashboard and each image's reverse-search panel show separate local usage cards.
Each card shows used requests, the limit, remaining requests, percentage used and reset date.
A warning appears at 80%. Exhausted providers are blocked until the first of the next month
at 00:00 UTC, or until the administrator increases the local limit.

| Provider | Server environment variable | Default local limit |
|---|---|---|
| SearchApi | `SEARCHAPI_MONTHLY_LIMIT` | 100 per UTC calendar month |
| SauceNAO | `SAUCENAO_MONTHLY_LIMIT` | 100 per UTC calendar month |

Set either variable to a whole number before starting the wallet. Use `0` to disable the
provider. An invalid value blocks that provider until corrected. For example, set
`$env:SAUCENAO_MONTHLY_LIMIT = "50"` in PowerShell and restart the wallet to apply the new limit.
Usage for the current month stays in SQLite across restarts and image deletion.

The provider may apply account-specific limits independently of the wallet's
monthly budget. Check your account before raising the local limit.
See [SauceNAO usage](https://saucenao.com/user.php?page=search-usage) and
[SauceNAO's terms](https://saucenao.com/legal.html).

HTTP errors and requests that time out after dispatch count. Validation failures, blocked
requests, connection failures known to occur before dispatch, cached results and manual
Google Lens searches use no quota. SearchApi sends one request per uncached submission.
Each SauceNAO retry that is sent uses one slot. Counters reflect this wallet database since
the update, and older audit records are preserved. Provider dashboards track account usage
from other clients and any earlier searches. A process exit during an in-flight request can
leave that slot counted to protect the limit.

## Manual Google Lens search

**Search with Google Lens** opens [Google Lens](https://lens.google.com/) in a new tab.
The link contains no image or vault identifier. Select and upload the file yourself there.
Results stay on Google Lens. This option needs no API key or billing setup and works
independently of Google Cloud Vision and SauceNAO.

## Google Cloud Vision (Web Detection)

Environment variables checked by `integrations/reverse_image_search/client.py`:

| Variable | Meaning |
| --- | --- |
| `GOOGLE_API_KEY`, `GOOGLE_CLOUD_VISION_API_KEY`, `WALLET_GOOGLE_API_KEY` | API key for Cloud Vision (first non-empty one wins) |
| `GOOGLE_APPLICATION_CREDENTIALS`, `WALLET_GOOGLE_APPLICATION_CREDENTIALS`, `GOOGLE_WEB_DETECTION_CREDENTIALS`, `GOOGLE_CLOUD_VISION_CREDENTIALS` | Path to a service-account JSON file |
| `GOOGLE_CLOUD_VISION_CREDENTIALS_JSON`, `GOOGLE_SERVICE_ACCOUNT_JSON`, `GOOGLE_APPLICATION_CREDENTIALS_JSON` | Service-account JSON as a string |

Setup with an API key:

1. In the Google Cloud Console create or select a project.
2. Enable the **Cloud Vision API** for that project (APIs & Services ->
   Library -> Cloud Vision API -> Enable). Billing must be active.
3. Create an API key (APIs & Services -> Credentials -> Create credentials ->
   API key). Restrict the key to the Cloud Vision API and, if possible, to
   this machine.
4. Set the variable for the current shell only, for example:

   PowerShell:

   ```powershell
   $env:GOOGLE_API_KEY = "your-key-here"
   .\.venv\Scripts\python.exe app.py
   ```

   Linux/macOS:

   ```bash
   export GOOGLE_API_KEY="your-key-here"
   .venv/bin/python app.py
   ```

5. Run one analysis with reverse-search consent ticked. The provider table
   shows `google_web_detection` as `ok` with real matches, or `error` with the
   HTTP reason.

The client sends the image to `images:annotate` (Web Detection) with a 30 s
timeout. HTTP 403 means the API is not enabled, billing is off, or the key is
restricted; HTTP 429 means the quota or rate limit was reached.

## SauceNAO

Environment variables checked by
`integrations/reverse_image_search/providers.py`:

* `SAUCENAO_API_KEY` (preferred)
* `SAUCENAO_KEY` (alternative)

Setup:

1. Create an account at https://saucenao.com/ .
2. Open the account page and copy the API key.
3. Set it for the current shell only:

   ```powershell
   $env:SAUCENAO_API_KEY = "your-key-here"
   ```

   ```bash
   export SAUCENAO_API_KEY="your-key-here"
   ```

4. A consented analysis sends the image to `https://saucenao.com/search.php` with
   `output_type=2` (JSON), `db=999`, `numres=10` and a 30 s timeout. The key is
   sent in the multipart request body. The API
   response header contains `short_limit`, `short_remaining`, `long_limit` and
   `long_remaining`. A free account has a small number of searches per 30 s
   and per day. Results are returned with SauceNAO's similarity value; a low
   similarity (for example 25-32 %) is a weak similarity hit, not a match.

## Other providers in the component

| Provider | Requirement | Status when missing |
| --- | --- | --- |
| IQDB | none (public HTML endpoint) | error with the HTTP reason |
| Wikimedia search | search terms from OCR text | `commons.wikimedia.org` must be reachable; if it is not, the provider reports a connection error |
| Web search (DuckDuckGo HTML) | search terms from OCR text | error with the HTTP reason |
| Google Lens | Manual link only | Automatic search is unavailable |
| Bing/Yandex/TinEye | No adapter in this project | `unavailable` |

Integrated search retries: up to 3 total attempts for HTTP 429, 5xx,
timeouts or connection failures. HTTP 401/403 and 404 errors are not retried.
The result tables never invent results: only rows returned by the provider
are shown, and each provider row carries its own state and error text.
