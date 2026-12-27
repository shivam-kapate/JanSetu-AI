# JanSetu-AI frontend design rules

## Product and brand
- Use the exact brand name `JanSetu-AI` in the shared header and browser title.
- Do not use government emblems, seals, logos, or claims of government affiliation.
- Do not show a top demo banner. Use only the footer line: “A HackFusion 4.0 prototype by Team Trident”.
- All page content is a prototype interface. Do not invent usage figures or service outcomes.

## Audience and style
- Citizens may be on a low-cost phone and may prefer Marathi or Hindi.
- Officers work through a dense queue on desktop and need usable phone layouts too.
- Use a calm light theme, plain language, Mukta, and sentence case.
- Shared colors: white `#FFFFFF`, section tint `#F6F5FB`, text `#1C2030`, muted `#555B6B`, border `#D9DAE2`, indigo `#4A2DB8`, saffron `#B85400`, danger `#B3261E`, success `#2E7D32`, attention `#9A5B00`.
- Use one centered container with a maximum width of 1200px. Keep spacing consistent and content unclipped.
- Keep body text at least 16px on citizen pages. Devanagari line-height is 1.6 or greater.
- Use lucide-react for icons. Give icon-only controls accessible names and visible keyboard focus.

## Motion
- Reveal sections on scroll, show progress along the four-step timeline, and add short hover feedback to buttons and cards.
- Use a recording waveform while the microphone is recording and a short page transition between routes.
- Keep motion between 150ms and 400ms and respect `prefers-reduced-motion`.

## Public pages
- The shared header is sticky and contains brand, role navigation, language controls, and text-size control.
- The welcome page scrolls through: hero with a custom SVG/CSS illustration, four steps, features, categories from the API, privacy, FAQ, and a clear call to action.
- Feature content covers voice in Marathi/Hindi/English, tracking, duplicate grouping, delay alerts, human review for sensitive cases, and disputes.
- Categories come from `GET /api/categories`; never hard-code a catalogue.
- The footer contains the prototype attribution line.
- Login and registration have accessible labels, validation, errors, and citizen/officer/admin demo controls. There is no captcha.
- Track complaint asks unauthenticated visitors to log in.

## Citizen pages
- Mobile-first, tested at 360px. The home page has a complaint textbox, mic record/stop/play/delete, permission errors, send, complaint list, and status filter.
- A draft receipt allows edits to description, taluka, and locality only. Show the category, department, urgency, missing details, and confidence returned by the API.
- Complaint detail shows the receipt, timeline, department, officer, due date, and related incident note. Citizens can confirm or dispute a resolution with a reason.
- Notifications show unread count and allow marking each item read.
- Do not show internal notes, other complaints’ confidence, or agent names.

## Officer and admin pages
- Officer navigation exposes queue, case detail (through each queue row), duplicate groups, SLA alerts, and audit log.
- Queue supports search, status, sensitive, taluka, department, sorting, due date, SLA risk, sentiment, confidence, and policy status.
- Sensitive cases have a textual “Sensitive: human review” label. Identity-hiding cases show redacted text and never expose name or contact details.
- Case detail shows original text, AI summary, policy reason, similar cases, status history, trace link, and confirmed assign/status/work-order actions.
- Duplicate groups remain suggestions until an officer confirms them; every grievance keeps its own ID.
- Admin navigation includes all officer pages plus searchable, read-only category, department, and complaint-history tables.
- Officer pages show: “AI output is a recommendation, not a verified fact.”

## API and safety
- Keep API calls in `src/api/client.js` and follow `API_CONTRACT.md` exactly.
- `VITE_USE_MOCK=true` uses response-shaped localStorage-backed mock data. Otherwise use `VITE_API_URL`.
- Do not add endpoints or send client-provided category flags, confidence, SLA, department policy, or assignee values beyond the contracted action payloads.
- AI never rejects a grievance or decides legal liability. Sensitive or identity-hiding cases are never automatically resolved.
- Do not claim that a physical issue is fixed; citizens can confirm or dispute resolutions.
- No name, phone, or exact address is sent to Langfuse.

## Responsive and quality requirements
- Check layouts at 360px, 768px, and 1440px. Pages scroll normally; tables can scroll horizontally inside their own region.
- Every data screen has loading, empty, and error states. Actions have visible outcomes and keyboard focus.
- Respect contrast and reduced-motion preferences. Avoid gradients, glass effects, emoji icons, and vanity statistics.
