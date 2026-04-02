"""Dataset loading for LLM inference benchmarking.

Supports four modes:
1. ShareGPT — real user conversations (vLLM benchmark standard)
2. Dolly — human-written instructions (FriendliAI benchmark standard)
3. Synthetic — controlled input/output length distribution
4. Agentic — simulated multi-turn agentic workflow for prefix caching measurement
"""

import json
import random

from pydantic import BaseModel

from src.config import (
    SUPPORTED_DATASETS,
    DEFAULT_NUM_PROMPTS,
    SYNTHETIC_INPUT_MEAN,
    SYNTHETIC_INPUT_STD,
    SYNTHETIC_OUTPUT_MEAN,
    SYNTHETIC_OUTPUT_STD,
)


class Prompt(BaseModel):
    text: str
    max_tokens: int
    messages: list[dict] | None = None  # For multi-turn (agentic mode)


def load_sharegpt(num_prompts: int = DEFAULT_NUM_PROMPTS) -> list[Prompt]:
    """Load prompts from ShareGPT dataset (real user conversations).

    Used by vLLM official benchmarks.
    """
    from datasets import load_dataset

    ds = load_dataset(SUPPORTED_DATASETS["sharegpt"], split="train")
    prompts = []

    for item in ds:
        conversations = item.get("conversations", [])
        if not conversations:
            continue
        # Take the first human message
        human_msgs = [c for c in conversations if c.get("from") == "human"]
        if not human_msgs:
            continue
        text = human_msgs[0].get("value", "").strip()
        if not text or len(text) < 10:
            continue

        # Estimate output length from the assistant response
        assistant_msgs = [c for c in conversations if c.get("from") == "gpt"]
        if assistant_msgs:
            # Rough token estimate: ~4 chars per token
            max_tokens = min(max(len(assistant_msgs[0].get("value", "")) // 4, 64), 2048)
        else:
            max_tokens = 256

        prompts.append(Prompt(text=text, max_tokens=max_tokens))
        if len(prompts) >= num_prompts:
            break

    print(f"Loaded {len(prompts)} prompts from ShareGPT")
    return prompts


def load_dolly(num_prompts: int = DEFAULT_NUM_PROMPTS) -> list[Prompt]:
    """Load prompts from Databricks Dolly dataset.

    Used by FriendliAI official benchmarks.
    """
    from datasets import load_dataset

    ds = load_dataset(SUPPORTED_DATASETS["dolly"], split="train")
    prompts = []

    for item in ds:
        instruction = item.get("instruction", "").strip()
        context = item.get("context", "").strip()
        if not instruction:
            continue

        # Combine instruction + context as the prompt
        text = instruction
        if context:
            text = f"{instruction}\n\nContext:\n{context}"

        # Estimate output length from the response
        response = item.get("response", "")
        max_tokens = min(max(len(response) // 4, 64), 2048)

        prompts.append(Prompt(text=text, max_tokens=max_tokens))
        if len(prompts) >= num_prompts:
            break

    print(f"Loaded {len(prompts)} prompts from Dolly")
    return prompts


def load_synthetic(
    num_prompts: int = DEFAULT_NUM_PROMPTS,
    input_mean: int = SYNTHETIC_INPUT_MEAN,
    input_std: int = SYNTHETIC_INPUT_STD,
    output_mean: int = SYNTHETIC_OUTPUT_MEAN,
    output_std: int = SYNTHETIC_OUTPUT_STD,
) -> list[Prompt]:
    """Generate synthetic prompts with controlled length distribution.

    Useful for testing specific input/output length scenarios:
    - Short input / long output (generation-heavy)
    - Long input / short output (prefill-heavy)
    """
    prompts = []
    # Use a fixed word pool for reproducibility
    word_pool = (
        "the quick brown fox jumps over lazy dog and cat while "
        "running through forest with bright sunshine above clouds "
        "creating beautiful shadows on green meadow below mountain "
        "where river flows into deep blue ocean near sandy beach "
        "with seagulls flying high in warm summer breeze today "
    ).split()

    for _ in range(num_prompts):
        # Sample input length (in approximate tokens, ~1 word per token)
        input_len = max(10, int(random.gauss(input_mean, input_std)))
        max_tokens = max(32, int(random.gauss(output_mean, output_std)))

        # Generate text of approximate length
        words = [random.choice(word_pool) for _ in range(input_len)]
        text = " ".join(words)

        prompts.append(Prompt(text=text, max_tokens=max_tokens))

    print(f"Generated {len(prompts)} synthetic prompts "
          f"(input ~{input_mean}±{input_std}, output ~{output_mean}±{output_std} tokens)")
    return prompts


def load_agentic(num_turns: int = 20) -> list[Prompt]:
    """Generate a simulated agentic workflow for prefix caching measurement.

    Simulates a realistic coding agent session (~2K token system prompt,
    ~200-400 token messages per turn). Context grows from ~2K to ~10K+
    tokens over 20 turns, matching real-world coding agent patterns.

    Returns a list of Prompts with incrementally growing messages arrays.
    """
    # ~1.5K token system prompt (realistic coding agent instructions)
    system_prompt = (
        "You are an expert software engineering assistant. You help users with "
        "coding tasks by reading files, searching code, making edits, and running "
        "commands. Follow these guidelines strictly:\n\n"
        "## Core Principles\n"
        "1. Always read the relevant code before suggesting changes.\n"
        "2. Make minimal, focused changes. Do not refactor code you weren't asked to change.\n"
        "3. Prefer editing existing files over creating new ones.\n"
        "4. Write safe, secure code. Avoid command injection, XSS, SQL injection.\n"
        "5. Do not add features, docstrings, or type annotations beyond what was asked.\n"
        "6. When fixing a bug, verify the fix by running tests if available.\n\n"
        "## Response Format\n"
        "- Lead with the action, not the reasoning.\n"
        "- Use code blocks with language identifiers.\n"
        "- When editing files, show only the changed portion with enough context.\n"
        "- After making changes, briefly confirm what was done.\n\n"
        "## Error Handling\n"
        "- If a command fails, analyze the error before retrying.\n"
        "- If a file doesn't exist, search for similar files before giving up.\n"
        "- If tests fail after your change, investigate and fix the regression.\n\n"
        "## Project Context\n"
        "The current project is a Python web application using Flask with the "
        "following structure:\n"
        "  - src/app.py: Main application entry point with route definitions\n"
        "  - src/auth/: Authentication module (login, register, token management)\n"
        "  - src/models/: SQLAlchemy database models (User, Session, Profile)\n"
        "  - src/api/: REST API endpoints organized by domain\n"
        "  - src/middleware/: Request processing middleware (auth, logging, rate limiting)\n"
        "  - src/utils/: Shared utilities (validation, formatting, encryption)\n"
        "  - tests/: pytest test suite organized by module\n"
        "  - config/: Environment-specific configuration files\n"
        "  - migrations/: Alembic database migration scripts\n"
        "The application uses PostgreSQL for persistence, Redis for caching and "
        "session management, and Celery for background task processing. "
        "The API follows RESTful conventions with JWT-based authentication."
    )

    # ~500 token tool definitions (realistic tool schemas)
    tool_definitions = (
        "## Available Tools\n\n"
        "### read_file\n"
        "Read a file from the repository. Returns the file content with line numbers.\n"
        "Parameters:\n"
        "  - path (string, required): Absolute path to the file\n"
        "  - offset (integer, optional): Line number to start reading from\n"
        "  - limit (integer, optional): Maximum number of lines to read\n\n"
        "### grep\n"
        "Search for a pattern in files using regex. Returns matching lines with context.\n"
        "Parameters:\n"
        "  - pattern (string, required): Regular expression pattern to search for\n"
        "  - path (string, optional): Directory or file to search in\n"
        "  - glob (string, optional): File pattern to filter (e.g., '*.py')\n"
        "  - context (integer, optional): Number of context lines before/after match\n\n"
        "### edit_file\n"
        "Replace text in a file. The old_string must match exactly.\n"
        "Parameters:\n"
        "  - path (string, required): Path to the file to modify\n"
        "  - old_string (string, required): Exact text to find and replace\n"
        "  - new_string (string, required): Replacement text\n\n"
        "### run_command\n"
        "Execute a shell command and return stdout/stderr.\n"
        "Parameters:\n"
        "  - command (string, required): The shell command to execute\n"
        "  - timeout (integer, optional): Timeout in seconds (default: 30)\n\n"
        "### glob\n"
        "Find files matching a glob pattern.\n"
        "Parameters:\n"
        "  - pattern (string, required): Glob pattern (e.g., 'src/**/*.py')\n\n"
        "### write_file\n"
        "Create a new file or overwrite an existing file.\n"
        "Parameters:\n"
        "  - path (string, required): Path to the file to write\n"
        "  - content (string, required): Full content to write to the file\n"
    )

    # ~200-400 token user queries (realistic coding tasks with context)
    user_queries = [
        "I need you to look at the authentication module. Start by reading src/auth/login.py "
        "and src/auth/register.py. I want to understand how we're currently handling password "
        "validation and token generation. Also check if there are any security issues with "
        "the current implementation, especially around password hashing and JWT secret management.",

        "Search the codebase for all places where we make database queries. I'm concerned about "
        "N+1 query problems, especially in the API endpoints that return lists of users or "
        "profiles. Check src/api/ and src/models/ directories. Also look for any raw SQL queries "
        "that might be vulnerable to injection.",

        "There's a bug reported by QA: when a user tries to register with an email that already "
        "exists, the server returns a 500 Internal Server Error instead of a proper 409 Conflict "
        "response. The error trace points to src/auth/register.py line 47. Read the file, "
        "understand the issue, and fix it. Make sure to add proper error handling.",

        "Now I need you to add input validation to the registration endpoint. We need to validate: "
        "email format (must be valid email), password strength (min 8 chars, must contain uppercase, "
        "lowercase, digit, and special char), username (3-30 alphanumeric chars, no spaces). "
        "Use pydantic for the validation models. Create the models in src/utils/validators.py "
        "and integrate them into src/auth/register.py.",

        "Run the full test suite with pytest and show me the results. If there are failures, "
        "read the failing test files and the source code they test, then fix the issues. "
        "Make sure our registration changes didn't break any existing tests. Also check "
        "test coverage for the auth module.",

        "The test_register_duplicate_email test is still failing. It expects a 409 status code "
        "but gets 422. Read the test file tests/test_auth.py and the register endpoint code "
        "to understand the mismatch. The test was written before our changes, so either the test "
        "or the code needs to be updated. Fix whichever is incorrect.",

        "I want to add connection pooling to our database setup. Currently we create a new "
        "connection for each request in src/models/database.py. Refactor it to use SQLAlchemy's "
        "built-in connection pooling with these settings: pool_size=10, max_overflow=20, "
        "pool_timeout=30, pool_recycle=1800. Make sure to handle connection cleanup properly.",

        "Add comprehensive error handling to all API endpoints in src/api/. Each endpoint should "
        "catch specific exceptions (ValidationError, NotFoundError, AuthenticationError) and return "
        "appropriate HTTP status codes with structured error responses. The error response format "
        "should be: {\"error\": {\"code\": \"ERROR_CODE\", \"message\": \"Human readable message\"}}",

        "Create a new endpoint for user profile management. It should support GET /api/v1/profile "
        "(get current user's profile), PUT /api/v1/profile (update profile), and "
        "DELETE /api/v1/profile (soft delete). The profile model already exists in "
        "src/models/profile.py. Add the endpoint in src/api/profile.py and register the "
        "blueprint in src/app.py.",

        "Add rate limiting to the authentication endpoints to prevent brute force attacks. "
        "Use flask-limiter with Redis as the storage backend. Apply these limits: "
        "login: 5 attempts per minute per IP, register: 3 attempts per minute per IP, "
        "token refresh: 10 per minute per user. Add the configuration in src/middleware/rate_limit.py "
        "and apply it to the auth blueprint.",

        "Do a security review of all the changes we've made in this session. Check for: "
        "hardcoded secrets, SQL injection vulnerabilities, improper error messages that leak "
        "internal details, missing authentication on new endpoints, CORS configuration issues. "
        "Read through each modified file and report any findings.",

        "Update the project README.md with documentation for the new API endpoints we added. "
        "Include: endpoint URLs, HTTP methods, request/response formats with examples, "
        "authentication requirements, rate limiting details, and error codes. Follow the "
        "existing documentation style in the README.",

        "Add type hints to all functions in src/auth/login.py, src/auth/register.py, and "
        "src/auth/token.py. Use Python 3.10+ syntax (X | None instead of Optional[X]). "
        "Also add return type annotations. Don't change any logic, only add type information.",

        "Optimize the database queries in src/api/users.py. I noticed the list_users endpoint "
        "makes a separate query for each user's profile and role. Refactor to use eager loading "
        "with joinedload or selectinload. Also add pagination support (page, per_page parameters) "
        "if not already present.",

        "Add structured logging to the critical code paths. Use Python's structlog library with "
        "JSON output format. Add request_id correlation so we can trace requests across modules. "
        "Add logging to: authentication attempts, database queries (with timing), API endpoint "
        "entry/exit, and error handlers. Configure log levels per module in config/logging.yaml.",

        "Write comprehensive unit tests for the new profile endpoint. Cover: successful CRUD "
        "operations, authentication required (401 without token), authorization (can't access "
        "other user's profile), validation errors (invalid data), not found (deleted profile), "
        "concurrent updates (optimistic locking). Put tests in tests/test_profile.py.",

        "Search for and remove all unused imports across the project. Use the grep tool to find "
        "import statements, then check if the imported names are actually used in each file. "
        "Be careful not to remove imports that are used indirectly (re-exports, type checking blocks).",

        "Add a health check endpoint at GET /health that returns the service status. It should "
        "check: database connectivity (try a simple SELECT 1), Redis connectivity, disk space, "
        "memory usage. Return 200 if all checks pass, 503 if any critical check fails. Include "
        "response time for each check in the response body.",

        "Update requirements.txt with all new dependencies we've added: flask-limiter, pydantic, "
        "structlog, and any others. Pin exact versions for reproducibility. Also add a "
        "requirements-dev.txt with testing dependencies (pytest, pytest-cov, pytest-asyncio, "
        "factory-boy, faker).",

        "Create a summary of all changes made in this session. List each file that was modified "
        "or created, what was changed, and why. Group changes by category (security fixes, "
        "new features, refactoring, testing, documentation). This will be used for the PR "
        "description and code review.",
    ]

    # ~200-400 token assistant responses (realistic tool outputs + explanations)
    assistant_responses = [
        "I'll read the authentication files.\n\n```\n[Tool: read_file(path='src/auth/login.py')]\n```\n\n"
        "The login function at line 23 accepts username and password, queries the User model, "
        "and compares passwords using `bcrypt.checkpw()`. Token generation uses PyJWT with HS256.\n\n"
        "```python\ndef login(username: str, password: str) -> dict:\n    user = User.query.filter_by(username=username).first()\n"
        "    if not user or not bcrypt.checkpw(password.encode(), user.password_hash):\n"
        "        raise AuthenticationError('Invalid credentials')\n    token = jwt.encode({'user_id': user.id, 'exp': ...}, SECRET_KEY)\n"
        "    return {'token': token, 'user_id': user.id}\n```\n\n"
        "Security concern: `SECRET_KEY` is hardcoded as a string literal on line 8. This should "
        "be loaded from environment variables. The password hashing itself looks correct (bcrypt with "
        "salt), but the JWT expiration is set to 30 days which is too long for a security-sensitive app.",

        "Searching for database queries across the codebase.\n\n```\n[Tool: grep(pattern='query\\.|execute\\|select\\(', path='src/', glob='*.py')]\n```\n\n"
        "Found 47 query locations across 12 files. Key findings:\n\n"
        "**N+1 Issues (Critical):**\n"
        "- `src/api/users.py:34` - `for user in users: user.profile` triggers lazy load per user\n"
        "- `src/api/users.py:67` - Same pattern with `user.roles`\n"
        "- `src/api/teams.py:22` - `for team in teams: team.members` lazy loads members\n\n"
        "**Raw SQL (Potential Injection):**\n"
        "- `src/utils/search.py:15` - `db.execute(f\"SELECT * FROM users WHERE name LIKE '%{query}%'\")` "
        "This is vulnerable to SQL injection. Must use parameterized queries.\n\n"
        "**Recommendations:**\n"
        "1. Add `joinedload(User.profile)` to user list queries\n"
        "2. Replace raw SQL with SQLAlchemy ORM queries\n"
        "3. Add query count assertions in tests to prevent N+1 regressions",

        "Reading the register endpoint to understand the 500 error.\n\n```\n[Tool: read_file(path='src/auth/register.py')]\n```\n\n"
        "Found the issue at line 47. The code catches `IntegrityError` but re-raises it as a generic "
        "exception instead of returning a proper HTTP response:\n\n```python\n# Before (bug):\ntry:\n"
        "    db.session.add(user)\n    db.session.commit()\nexcept IntegrityError:\n"
        "    raise Exception('Registration failed')  # <-- Returns 500\n```\n\n"
        "Fixed to return 409 Conflict:\n\n```\n[Tool: edit_file(path='src/auth/register.py', "
        "old_string='    raise Exception(\\'Registration failed\\')', "
        "new_string='    db.session.rollback()\\n    return jsonify({\"error\": \"Email already registered\"}), 409')]\n```\n\n"
        "The fix rolls back the transaction and returns a proper 409 status with a descriptive error message.",

        "Creating the validation models with pydantic.\n\n```\n[Tool: write_file(path='src/utils/validators.py', content=...)]\n```\n\n"
        "Created `RegisterRequest` model with the following validations:\n"
        "- `email`: Uses `EmailStr` from pydantic for RFC 5322 validation\n"
        "- `password`: Custom validator checking length >= 8, uppercase, lowercase, digit, special char\n"
        "- `username`: Regex pattern `^[a-zA-Z0-9]{3,30}$`\n\n"
        "Integrated into register endpoint:\n```\n[Tool: edit_file(path='src/auth/register.py', ...)]\n```\n\n"
        "Added `@validate_request(RegisterRequest)` decorator that automatically validates "
        "the request body and returns 422 with field-level error details on validation failure.",

        "Running the test suite.\n\n```\n[Tool: run_command(command='cd /project && python -m pytest tests/ -v --tb=short --cov=src/auth')]\n```\n\n"
        "Results: 23 passed, 2 failed, 1 warning\n\n"
        "**Failures:**\n"
        "1. `tests/test_auth.py::test_register_duplicate_email` - Expected 409, got 422\n"
        "   The test sends an invalid email format which now triggers validation before the "
        "   duplicate check. Need to update test data.\n\n"
        "2. `tests/test_auth.py::test_register_weak_password` - New test needed for password "
        "   strength validation. Currently no test covers this.\n\n"
        "**Coverage:** src/auth/ at 78% (login.py: 92%, register.py: 71%, token.py: 68%)\n\n"
        "The validation changes are working but broke one existing test. I'll fix this next.",

        "Reading the failing test and the register code.\n\n```\n[Tool: read_file(path='tests/test_auth.py', offset=45, limit=20)]\n```\n\n"
        "The test was using `test@test` as the email (invalid format). With our new pydantic "
        "validation, this now fails at validation (422) before reaching the duplicate check (409).\n\n"
        "Fix: Update the test to use a valid email format:\n\n"
        "```\n[Tool: edit_file(path='tests/test_auth.py', "
        "old_string='email: test@test', new_string='email: existing@example.com')]\n```\n\n"
        "Also added a new test for password strength validation:\n```python\ndef test_register_weak_password(client):\n"
        "    resp = client.post('/auth/register', json={'email': 'new@example.com', 'password': '123', 'username': 'newuser'})\n"
        "    assert resp.status_code == 422\n    assert 'password' in resp.json['error']['details']\n```\n\n"
        "Re-running tests: 25 passed, 0 failed.",

        "Refactoring database connection to use connection pooling.\n\n```\n[Tool: read_file(path='src/models/database.py')]\n```\n\n"
        "Current setup creates a new engine per request. Refactoring:\n\n"
        "```\n[Tool: edit_file(path='src/models/database.py', ...)]\n```\n\n"
        "Changes made:\n"
        "- Added `pool_size=10, max_overflow=20, pool_timeout=30, pool_recycle=1800` to engine config\n"
        "- Added `pool_pre_ping=True` to detect stale connections\n"
        "- Added connection event listeners for logging pool status\n"
        "- Added graceful shutdown handler to dispose of the pool on app teardown\n\n"
        "```python\nengine = create_engine(\n    DATABASE_URL,\n    pool_size=10,\n    max_overflow=20,\n"
        "    pool_timeout=30,\n    pool_recycle=1800,\n    pool_pre_ping=True,\n)\n```",

        "Adding error handling to all API endpoints.\n\n```\n[Tool: grep(pattern='@.*\\.route', path='src/api/', glob='*.py')]\n```\n\n"
        "Found 14 endpoints across 4 files. Adding structured error handling:\n\n"
        "Created `src/api/errors.py` with error handler registrations:\n"
        "```python\ndef register_error_handlers(app):\n"
        "    @app.errorhandler(ValidationError)\n    def handle_validation(e):\n"
        "        return jsonify({'error': {'code': 'VALIDATION_ERROR', 'message': str(e)}}), 422\n\n"
        "    @app.errorhandler(NotFoundError)\n    def handle_not_found(e):\n"
        "        return jsonify({'error': {'code': 'NOT_FOUND', 'message': str(e)}}), 404\n\n"
        "    @app.errorhandler(AuthenticationError)\n    def handle_auth(e):\n"
        "        return jsonify({'error': {'code': 'UNAUTHORIZED', 'message': str(e)}}), 401\n```\n\n"
        "Registered handlers in `src/app.py` and wrapped each endpoint with try/except for "
        "domain-specific error types. All error responses now follow the consistent format.",

        "Creating the profile management endpoint.\n\n```\n[Tool: read_file(path='src/models/profile.py')]\n```\n\n"
        "Profile model has: id, user_id, display_name, bio, avatar_url, created_at, updated_at.\n\n"
        "Created `src/api/profile.py`:\n```python\nprofile_bp = Blueprint('profile', __name__)\n\n"
        "@profile_bp.route('/api/v1/profile', methods=['GET'])\n@require_auth\ndef get_profile():\n"
        "    profile = Profile.query.filter_by(user_id=g.current_user.id).first_or_404()\n"
        "    return jsonify(profile.to_dict())\n\n"
        "@profile_bp.route('/api/v1/profile', methods=['PUT'])\n@require_auth\n"
        "@validate_request(ProfileUpdateRequest)\ndef update_profile():\n    ...\n\n"
        "@profile_bp.route('/api/v1/profile', methods=['DELETE'])\n@require_auth\n"
        "def delete_profile():\n    # Soft delete: set deleted_at timestamp\n    ...\n```\n\n"
        "Registered blueprint in `src/app.py`.",

        "Adding rate limiting with flask-limiter.\n\n```\n[Tool: write_file(path='src/middleware/rate_limit.py', content=...)]\n```\n\n"
        "Configuration:\n```python\nlimiter = Limiter(\n    app=app,\n    key_func=get_remote_address,\n"
        "    storage_uri='redis://localhost:6379/1',\n    default_limits=['100 per minute'],\n)\n\n"
        "# Auth-specific limits\n@auth_bp.route('/login', methods=['POST'])\n"
        "@limiter.limit('5 per minute')\ndef login(): ...\n\n"
        "@auth_bp.route('/register', methods=['POST'])\n@limiter.limit('3 per minute')\n"
        "def register(): ...\n```\n\n"
        "Added custom error handler for 429 Too Many Requests that returns remaining time "
        "until the limit resets. Also added rate limit headers (X-RateLimit-Limit, "
        "X-RateLimit-Remaining, X-RateLimit-Reset) to all responses.",

        "Performing security review of all changes.\n\n```\n[Tool: grep(pattern='SECRET|KEY|PASSWORD|TOKEN', path='src/', glob='*.py')]\n```\n\n"
        "**Findings:**\n\n"
        "1. **CRITICAL** - `src/auth/login.py:8`: JWT secret still references `SECRET_KEY = 'mysecret123'`. "
        "Fix: `SECRET_KEY = os.environ['JWT_SECRET_KEY']`\n\n"
        "2. **MEDIUM** - `src/api/errors.py:34`: Error handler includes stack trace in response "
        "when `DEBUG=True`. Fix: Only include trace in development mode.\n\n"
        "3. **LOW** - `src/api/profile.py`: Missing `@require_auth` on DELETE endpoint. "
        "Already fixed during creation, but verified.\n\n"
        "4. **OK** - CORS configuration in `src/app.py` correctly restricts origins.\n"
        "5. **OK** - All new endpoints require authentication.\n"
        "6. **OK** - Rate limiting is properly applied.\n\n"
        "Applied fix for finding #1:\n```\n[Tool: edit_file(path='src/auth/login.py', ...)]\n```",

        "Updating the README with new endpoint documentation.\n\n```\n[Tool: read_file(path='README.md')]\n```\n\n"
        "Added the following sections to the API documentation:\n\n"
        "```\n[Tool: edit_file(path='README.md', ...)]\n```\n\n"
        "Added documentation for:\n"
        "- `POST /auth/register` - Registration with validation rules and example request/response\n"
        "- `GET /api/v1/profile` - Get profile with auth header example\n"
        "- `PUT /api/v1/profile` - Update profile with field descriptions\n"
        "- `DELETE /api/v1/profile` - Soft delete with explanation\n"
        "- `GET /health` - Health check response format\n"
        "- Rate limiting section with limits per endpoint and 429 response format\n"
        "- Error response format with all error codes documented",

        "Adding type hints to the auth module files.\n\n"
        "```\n[Tool: read_file(path='src/auth/login.py')]\n[Tool: read_file(path='src/auth/register.py')]\n"
        "[Tool: read_file(path='src/auth/token.py')]\n```\n\n"
        "Applied type hints using Python 3.10+ syntax:\n\n"
        "```python\n# Before:\ndef login(username, password):\n    user = User.query.filter_by(username=username).first()\n\n"
        "# After:\ndef login(username: str, password: str) -> dict[str, str | int]:\n"
        "    user: User | None = User.query.filter_by(username=username).first()\n```\n\n"
        "Applied to all 12 functions across the 3 files. No logic changes, only type annotations. "
        "Used `from __future__ import annotations` for forward references.",

        "Optimizing database queries in the users endpoint.\n\n"
        "```\n[Tool: read_file(path='src/api/users.py')]\n```\n\n"
        "Before optimization: 47 queries for listing 10 users (1 list + 10 profile + 10 roles + ...)\n"
        "After optimization: 3 queries total using eager loading.\n\n"
        "```python\n# Before:\nusers = User.query.all()  # N+1 on .profile and .roles\n\n"
        "# After:\nusers = User.query.options(\n    joinedload(User.profile),\n"
        "    selectinload(User.roles)\n).paginate(page=page, per_page=per_page)\n```\n\n"
        "Also added pagination: `GET /api/v1/users?page=1&per_page=20`\n"
        "Response includes: `{\"users\": [...], \"total\": 156, \"page\": 1, \"pages\": 8}`",

        "Adding structured logging with structlog.\n\n"
        "```\n[Tool: write_file(path='config/logging.yaml', content=...)]\n"
        "[Tool: write_file(path='src/middleware/logging.py', content=...)]\n```\n\n"
        "Configuration:\n"
        "- JSON output format for production, colored console for development\n"
        "- Request ID generated per request and propagated via `g.request_id`\n"
        "- Log levels: auth=INFO, database=WARNING, api=INFO, middleware=DEBUG\n\n"
        "Added logging to:\n"
        "- Auth attempts: `logger.info('login_attempt', username=username, success=True, ip=request.remote_addr)`\n"
        "- Database queries: `logger.warning('slow_query', duration_ms=elapsed, query=str(query))` (>100ms)\n"
        "- API endpoints: entry/exit with request_id, method, path, status_code, duration\n"
        "- Error handlers: full exception info with request context",

        "Writing unit tests for the profile endpoint.\n\n"
        "```\n[Tool: write_file(path='tests/test_profile.py', content=...)]\n```\n\n"
        "Created 8 tests:\n"
        "1. `test_get_profile_success` - Authenticated user gets their profile\n"
        "2. `test_get_profile_unauthorized` - 401 without auth token\n"
        "3. `test_update_profile_success` - Update display_name and bio\n"
        "4. `test_update_profile_invalid_data` - 422 with invalid fields\n"
        "5. `test_update_profile_unauthorized` - 401 without token\n"
        "6. `test_delete_profile_success` - Soft delete sets deleted_at\n"
        "7. `test_delete_profile_still_accessible` - Deleted profile returns 404 on GET\n"
        "8. `test_cannot_access_other_profile` - 403 when accessing another user's profile\n\n"
        "All 8 tests passing. Used factory_boy for test data generation.",

        "Searching for unused imports.\n\n"
        "```\n[Tool: run_command(command='cd /project && python -m pyflakes src/')]\n```\n\n"
        "Found 7 unused imports across 4 files:\n"
        "- `src/auth/login.py:3` - `from datetime import date` (only `datetime` is used)\n"
        "- `src/auth/register.py:5` - `import hashlib` (replaced by bcrypt)\n"
        "- `src/api/users.py:2` - `from flask import abort` (replaced by custom error handler)\n"
        "- `src/api/users.py:7` - `from src.utils.cache import cache_response` (removed feature)\n"
        "- `src/api/teams.py:1` - `import json` (not used)\n"
        "- `src/models/user.py:4` - `from sqlalchemy import event` (not used)\n"
        "- `src/utils/formatting.py:2` - `import re` (not used)\n\n"
        "Removed all 7 unused imports. Verified no `TYPE_CHECKING` blocks reference them.",

        "Adding health check endpoint.\n\n"
        "```\n[Tool: write_file(path='src/api/health.py', content=...)]\n```\n\n"
        "Created `GET /health` endpoint:\n```python\n@health_bp.route('/health')\ndef health_check():\n"
        "    checks = {\n        'database': check_db(),\n        'redis': check_redis(),\n"
        "        'disk': check_disk(),\n        'memory': check_memory(),\n    }\n"
        "    status = 'healthy' if all(c['ok'] for c in checks.values()) else 'unhealthy'\n"
        "    code = 200 if status == 'healthy' else 503\n"
        "    return jsonify({'status': status, 'checks': checks, 'uptime': get_uptime()}), code\n```\n\n"
        "Each check includes response time: `{'ok': True, 'latency_ms': 2.3}`\n"
        "Database check: `SELECT 1`, Redis check: `PING`, Disk: `shutil.disk_usage`, Memory: `psutil`",

        "Updating requirements files.\n\n"
        "```\n[Tool: read_file(path='requirements.txt')]\n```\n\n"
        "Updated requirements.txt:\n```\n[Tool: edit_file(path='requirements.txt', ...)]\n```\n\n"
        "Added with pinned versions:\n"
        "- flask-limiter==3.5.1\n- pydantic[email]==2.6.1\n- structlog==24.1.0\n- psutil==5.9.8\n\n"
        "Created requirements-dev.txt:\n```\n[Tool: write_file(path='requirements-dev.txt', content=...)]\n```\n"
        "- pytest==8.0.2\n- pytest-cov==4.1.0\n- pytest-asyncio==0.23.5\n"
        "- factory-boy==3.3.0\n- faker==23.2.1\n- pyflakes==3.2.0",

        "Session summary - all changes made:\n\n"
        "**Security Fixes (3 files):**\n"
        "- Fixed hardcoded JWT secret in login.py (moved to env var)\n"
        "- Fixed 500 error on duplicate registration (now returns 409)\n"
        "- Removed stack traces from production error responses\n\n"
        "**New Features (5 files created):**\n"
        "- Profile CRUD endpoint (src/api/profile.py)\n"
        "- Health check endpoint (src/api/health.py)\n"
        "- Input validation models (src/utils/validators.py)\n"
        "- Rate limiting middleware (src/middleware/rate_limit.py)\n"
        "- Structured logging (src/middleware/logging.py + config/logging.yaml)\n\n"
        "**Refactoring (4 files modified):**\n"
        "- Database connection pooling (src/models/database.py)\n"
        "- N+1 query optimization with eager loading (src/api/users.py)\n"
        "- Type hints added to auth module (3 files)\n"
        "- Removed 7 unused imports (4 files)\n\n"
        "**Testing (2 files):**\n"
        "- Fixed existing test (tests/test_auth.py)\n"
        "- Added 8 new tests (tests/test_profile.py)\n\n"
        "**Documentation:**\n"
        "- Updated README with all new endpoints and rate limits\n"
        "- Updated requirements.txt and created requirements-dev.txt\n\n"
        "Total: 14 files modified, 7 files created. All 33 tests passing.",
    ]

    prompts = []
    messages = [
        {"role": "system", "content": f"{system_prompt}\n\n{tool_definitions}"},
    ]

    for turn in range(min(num_turns, len(user_queries))):
        messages.append({"role": "user", "content": user_queries[turn]})

        prompts.append(Prompt(
            text="",
            max_tokens=256,
            messages=[dict(m) for m in messages],
        ))

        messages.append({"role": "assistant", "content": assistant_responses[turn]})

    # Estimate token count (~4 chars per token)
    total_chars = sum(len(m["content"]) for m in messages)
    print(f"Generated {len(prompts)} agentic prompts "
          f"(prefix grows from ~{len(system_prompt + tool_definitions)//4} "
          f"to ~{total_chars//4} tokens)")
    return prompts


def load_jsonl(path: str) -> list[Prompt]:
    """Load prompts from a custom JSONL file."""
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                prompts.append(Prompt(
                    text=data["prompt"],
                    max_tokens=data.get("max_tokens", 256),
                ))
    print(f"Loaded {len(prompts)} prompts from {path}")
    return prompts


def load_prompts(
    dataset: str,
    num_prompts: int = DEFAULT_NUM_PROMPTS,
    **kwargs,
) -> list[Prompt]:
    """Load prompts from the specified dataset.

    Args:
        dataset: One of "sharegpt", "dolly", "synthetic", or a path to JSONL file.
        num_prompts: Number of prompts to load.
        **kwargs: Additional arguments for synthetic mode (input_mean, etc.)
    """
    if dataset == "sharegpt":
        return load_sharegpt(num_prompts)
    elif dataset == "dolly":
        return load_dolly(num_prompts)
    elif dataset == "synthetic":
        return load_synthetic(num_prompts, **kwargs)
    elif dataset == "agentic":
        return load_agentic(num_prompts)
    else:
        # Treat as JSONL file path
        return load_jsonl(dataset)
