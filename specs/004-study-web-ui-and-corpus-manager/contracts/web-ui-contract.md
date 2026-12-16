# Web UI Routes & Static Security Contract: Spec 004

**Feature**: `004-study-web-ui-and-corpus-manager`

## HTTP Routes Added to FastAPI (`src/boe_study_agent/api/app.py`)

| Route | Response | Purpose |
| :--- | :--- | :--- |
| `GET /` | `200 text/html; charset=utf-8` | Serves `src/boe_study_agent/web/index.html` |
| `GET /static/{path}` | `200` CSS/JS/assets | Serves `src/boe_study_agent/web/static/*` |

## Static Files Layout

```text
src/boe_study_agent/web/
├── __init__.py
├── index.html
└── static/
    ├── styles.css
    ├── theme.js
    ├── dom.js
    ├── api.js
    ├── app.js
    └── views/
        ├── tutor.js
        ├── exam.js
        ├── progress.js
        └── corpus.js
```

## Security & Accessibility Invariants (Verified by Automated Tests)

1. Zero occurrences of `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, or `eval(`
   in any `.html` or `.js` file under `src/boe_study_agent/web/`.
2. Zero `<input>` elements asking for API keys (`api_key`, `apikey`, `openai_key`, `token`).
3. Every API call talks strictly to same-origin `/api/v1/*` endpoints.
4. All user-visible copy is in clear, idiomatic Spanish tailored to AGE C1 candidates.
