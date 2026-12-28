# JanSetu AI Frontend

React and Vite interface for the JanSetu AI grievance redressal system. The app includes citizen, officer, and admin views, and can use either the backend API or the frontend's local mock mode.

## Requirements

- Node.js 18 or newer
- npm
- JanSetu backend running at `http://localhost:8000` for API mode

## Setup

From this directory (`frontend/`):

```bash
npm install
npm run dev
```

Vite prints the local URL after it starts (usually `http://localhost:5173`).

## Configuration

Create a `frontend/.env` file if you need to change the defaults:

```dotenv
VITE_API_URL=http://localhost:8000
VITE_USE_MOCK=false
```

- `VITE_API_URL` is the backend base URL. It defaults to `http://localhost:8000`.
- Set `VITE_USE_MOCK=true` to use the browser-based mock API instead of backend requests. Mock data is stored in `localStorage`; clear the site's local storage to reset it.

Restart the Vite dev server after changing environment variables. Vite exposes `VITE_` variables to browser code, so do not put secrets in them.

## Available commands

| Command | Description |
| --- | --- |
| `npm run dev` | Start the development server on all interfaces. |
| `npm run build` | Create a production build in `dist/`. |
| `npm run preview` | Serve the built app locally for a preview. |

## Backend connection

With mock mode disabled, the frontend sends API requests to `VITE_API_URL` and reads the bearer token from browser storage after login. The backend must allow requests from the frontend's origin. See the repository's [`API_CONTRACT.md`](../API_CONTRACT.md) for the available endpoints and payloads.

## Project layout

```text
src/
  api/client.js  API requests and optional mock implementation
  App.jsx        Application views and routing
  main.jsx       React entry point
  strings.js     Interface text
  style.css      Tailwind and global styles
```
