# Windows Setup — MetaTrader 5 Integration

Follow these steps exactly, in order. Steps 1–7 give you a working PAPER
platform; steps 8–11 connect a real MT5 terminal for DEMO mode.

## 1. Install Python

1. Download Python 3.11 (or newer) from https://www.python.org/downloads/windows/
2. Run the installer. **Tick "Add python.exe to PATH"** before clicking Install.
3. Open *Command Prompt* and verify: `python --version` → should print 3.11.x or newer.

## 2. Open the project

4. Download/clone this repository, e.g. to `C:\aegis-omega-swarm`.
5. In Command Prompt: `cd C:\aegis-omega-swarm`

## 3. Create the environment and install dependencies

6. `python -m venv .venv`
7. `.venv\Scripts\activate`
8. `pip install -e ".[dev]"`
9. For DEMO/LIVE only: `pip install MetaTrader5` (Windows-only package).

## 4. Configure `.env`

10. `aegis init` — this copies `.env.example` to `.env` and initializes the ledger.
11. Open `.env` in Notepad and set at minimum:
    - `AEGIS_MODE=PAPER` (leave as-is for now)
    - `AEGIS_API_ADMIN_TOKEN=` → paste the output of
      `python -c "import secrets; print(secrets.token_urlsafe(32))"`
12. Never commit `.env`. It is git-ignored.

## 5. Verify

13. `aegis doctor` — every check should say `[OK ]` (the MetaTrader5 package
    check may say FAIL if you skipped step 9; that is fine for PAPER).

## 6. Run PAPER mode

14. `aegis paper`
15. Open http://127.0.0.1:8787/ in your browser — the command centre appears.
    Paste your admin token into the token box to enable the control buttons.

## 7. Stop the platform safely

16. Press `Ctrl+C` in the Command Prompt window, **or** click HALT in the
    dashboard. Positions in PAPER mode are simulated and safe to abandon.

## 8. Connect MetaTrader 5 (DEMO)

17. Install MetaTrader 5 from your broker and log into a **demo** account.
18. In the terminal: *Tools → Options → Expert Advisors* → enable
    **Allow algorithmic trading**.
19. In `.env` set:
    ```
    AEGIS_MODE=DEMO
    AEGIS_MT5_TERMINAL_PATH=C:\Program Files\MetaTrader 5\terminal64.exe
    AEGIS_MT5_LOGIN=<your demo login>
    AEGIS_MT5_PASSWORD=<your demo password>       (the TRADE password, not investor)
    AEGIS_MT5_SERVER=<your broker server name>
    ```
20. Verify connectivity: `aegis account-info` then `aegis discover-symbols`.
    Discovery resolves broker symbol suffixes (EURUSD.pro, GOLDm, …) automatically.

## 9. Compile and attach the safety EA (recommended for DEMO, required for LIVE)

21. Open MetaEditor (F4 inside the MT5 terminal).
22. File → Open → select `mt5\AegisOmegaExecutor.mq5` from this repository
    (or copy it into `MQL5\Experts\` first).
23. Press **F7** to compile. It must report *0 errors*.
24. Generate a shared secret:
    `python -c "import secrets; print(secrets.token_hex(32))"`
    Put it in `.env` as `AEGIS_EA_SHARED_SECRET=` **and** in the EA input
    `InpSharedSecret` when attaching.
25. Drag the EA onto any chart. Review its inputs (local volume/position/daily
    loss caps) — these are terminal-side hard limits that back up the Python
    risk authority. Ensure the smiling-face icon shows algorithmic trading on.

## 10. Run DEMO mode

26. `aegis demo` — the platform refuses to start if a LIVE account is detected
    while DEMO is configured, or if investor (read-only) credentials are used.
27. Watch the dashboard at http://127.0.0.1:8787/.

## 11. Viewing logs

28. Structured JSON logs stream to the Command Prompt window.
29. The decision/audit trail is in the SQLite ledger (`aegis.db`):
    `aegis report` summarizes it; any SQLite browser can open it read-only.
30. EA-side logs: MT5 terminal *Experts* and *Journal* tabs.

## LIVE mode

LIVE is intentionally hard to reach. See `docs/OPERATIONS.md` — you must set
three environment interlocks, use a trade (non-investor) login, and type the
confirmation phrase interactively when `aegis live` asks for it. Test in DEMO
first, for as long as it takes to trust the system's behaviour. No part of
this software guarantees profit; live trading can lose all deposited funds.
