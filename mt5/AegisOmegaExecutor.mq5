//+------------------------------------------------------------------+
//| AegisOmegaExecutor.mq5                                            |
//| AEGIS OMEGA SWARM — terminal-side safety controller               |
//|                                                                   |
//| Reads authenticated JSON command files written by the Python      |
//| backend into MQL5\Files\AEGIS\, validates them (HMAC-SHA256       |
//| signature, staleness, duplicates, symbol/volume/stops/margin/     |
//| session/local risk caps), executes through CTrade, writes signed  |
//| acknowledgements, persists recovery state, and FAILS CLOSED:      |
//| any validation failure rejects the command; a lost Python         |
//| heartbeat (when enabled) halts new entries and can flatten.       |
//|                                                                   |
//| Compile: MetaEditor -> open this file -> F7 (needs no includes    |
//| beyond the standard library). Attach to any chart; inputs below.  |
//+------------------------------------------------------------------+
#property copyright "AEGIS OMEGA SWARM"
#property version   "1.10"
#property strict

#include <Trade\Trade.mqh>

//--- inputs -----------------------------------------------------------------
input string  InpSharedSecret      = "";      // Shared secret (must match AEGIS_EA_SHARED_SECRET)
input long    InpMagic             = 902501;  // Magic number for all AEGIS orders
input int     InpMaxCommandAgeSec  = 30;      // Reject commands older than this
input double  InpMaxVolumePerOrder = 1.0;     // Local hard cap: volume per order
input int     InpMaxOpenPositions  = 15;      // Local hard cap: open AEGIS positions
input double  InpMaxDailyLossPct   = 3.0;     // Local hard cap: daily realized loss %
input double  InpMinMarginLevelPct = 300.0;   // Refuse entries below this margin level
input int     InpHeartbeatTimeout  = 0;       // Seconds; 0 = heartbeat check disabled
input bool    InpFlattenOnHbLoss   = false;   // Close all if heartbeat lost
input int     InpPollMs            = 250;     // Command poll interval

//--- state ------------------------------------------------------------------
CTrade  trade;
string  g_dir        = "AEGIS\\";
string  g_seen_file  = "AEGIS\\seen_ids.dat";
string  g_seen_ids[];                 // processed command ids (recovery-persistent)
int     g_seen_count = 0;
double  g_day_start_balance = 0.0;
int     g_day_of_year = -1;
bool    g_halted = false;

//+------------------------------------------------------------------+
//| SHA-256 / HMAC via terminal crypto                                |
//+------------------------------------------------------------------+
string BytesToHex(const uchar &bytes[])
  {
   string s = "";
   for(int i = 0; i < ArraySize(bytes); i++)
      s += StringFormat("%02x", bytes[i]);
   return s;
  }

void Sha256Raw(const uchar &data[], uchar &digest[])
  {
   uchar key[];                      // unused for plain hash
   CryptEncode(CRYPT_HASH_SHA256, data, key, digest);
  }

// HMAC-SHA256(key, msg) — RFC 2104 built on the terminal's SHA-256.
string HmacSha256(const string key_str, const string msg)
  {
   uchar key[];
   StringToCharArray(key_str, key, 0, StringLen(key_str), CP_UTF8);
   if(ArraySize(key) > 64)
     {
      uchar hashed[];
      Sha256Raw(key, hashed);
      ArrayCopy(key, hashed);
      ArrayResize(key, ArraySize(hashed));
     }
   uchar ipad[64], opad[64];
   for(int i = 0; i < 64; i++)
     {
      uchar k = (i < ArraySize(key)) ? key[i] : (uchar)0;
      ipad[i] = (uchar)(k ^ 0x36);
      opad[i] = (uchar)(k ^ 0x5c);
     }
   uchar msg_bytes[];
   StringToCharArray(msg, msg_bytes, 0, StringLen(msg), CP_UTF8);
   uchar inner[];
   ArrayResize(inner, 64 + ArraySize(msg_bytes));
   ArrayCopy(inner, ipad, 0, 0, 64);
   ArrayCopy(inner, msg_bytes, 64, 0, ArraySize(msg_bytes));
   uchar inner_hash[];
   Sha256Raw(inner, inner_hash);
   uchar outer[];
   ArrayResize(outer, 64 + ArraySize(inner_hash));
   ArrayCopy(outer, opad, 0, 0, 64);
   ArrayCopy(outer, inner_hash, 64, 0, ArraySize(inner_hash));
   uchar final_hash[];
   Sha256Raw(outer, final_hash);
   return BytesToHex(final_hash);
  }

//+------------------------------------------------------------------+
//| Minimal JSON helpers (flat objects produced by the bridge)        |
//+------------------------------------------------------------------+
string JsonGetString(const string json, const string key)
  {
   string pat = "\"" + key + "\":";
   int p = StringFind(json, pat);
   if(p < 0) return "";
   p += StringLen(pat);
   while(p < StringLen(json) && StringGetCharacter(json, p) == ' ') p++;
   if(StringGetCharacter(json, p) != '"') return "";
   p++;
   int e = StringFind(json, "\"", p);
   if(e < 0) return "";
   return StringSubstr(json, p, e - p);
  }

double JsonGetNumber(const string json, const string key)
  {
   string pat = "\"" + key + "\":";
   int p = StringFind(json, pat);
   if(p < 0) return 0.0;
   p += StringLen(pat);
   int e = p;
   while(e < StringLen(json))
     {
      ushort c = StringGetCharacter(json, e);
      if((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') e++;
      else break;
     }
   if(e == p) return 0.0;
   return StringToDouble(StringSubstr(json, p, e - p));
  }

bool JsonIsNull(const string json, const string key)
  {
   string pat = "\"" + key + "\":";
   int p = StringFind(json, pat);
   if(p < 0) return true;
   return StringFind(json, "null", p) == p + StringLen(pat);
  }

// Extract the exact canonical body substring so the signature verifies
// byte-for-byte against what Python signed.
string ExtractBody(const string envelope)
  {
   int p = StringFind(envelope, "\"body\":");
   if(p < 0) return "";
   p += 8;
   while(p < StringLen(envelope) && StringGetCharacter(envelope, p) != '{') p++;
   int depth = 0;
   for(int i = p; i < StringLen(envelope); i++)
     {
      ushort c = StringGetCharacter(envelope, i);
      if(c == '{') depth++;
      if(c == '}')
        {
         depth--;
         if(depth == 0)
            return StringSubstr(envelope, p, i - p + 1);
        }
     }
   return "";
  }

//+------------------------------------------------------------------+
//| Duplicate tracking with disk persistence (restart recovery)       |
//+------------------------------------------------------------------+
bool SeenId(const string id)
  {
   for(int i = 0; i < g_seen_count; i++)
      if(g_seen_ids[i] == id) return true;
   return false;
  }

void RememberId(const string id)
  {
   ArrayResize(g_seen_ids, g_seen_count + 1);
   g_seen_ids[g_seen_count++] = id;
   int h = FileOpen(g_seen_file, FILE_WRITE | FILE_TXT | FILE_COMMON);
   if(h != INVALID_HANDLE)
     {
      for(int i = MathMax(0, g_seen_count - 500); i < g_seen_count; i++)
         FileWriteString(h, g_seen_ids[i] + "\n");
      FileClose(h);
     }
  }

void LoadSeenIds()
  {
   int h = FileOpen(g_seen_file, FILE_READ | FILE_TXT | FILE_COMMON);
   if(h == INVALID_HANDLE) return;
   while(!FileIsEnding(h))
     {
      string line = FileReadString(h);
      StringTrimRight(line);
      StringTrimLeft(line);
      if(StringLen(line) > 0)
        {
         ArrayResize(g_seen_ids, g_seen_count + 1);
         g_seen_ids[g_seen_count++] = line;
        }
     }
   FileClose(h);
   PrintFormat("AEGIS: recovered %d processed command ids", g_seen_count);
  }

//+------------------------------------------------------------------+
//| Acknowledgements                                                  |
//+------------------------------------------------------------------+
void WriteAck(const string id, const bool ok, const string detail,
              const ulong ticket = 0, const double price = 0.0)
  {
   string body = StringFormat(
      "{\"id\":\"%s\",\"ok\":%s,\"detail\":\"%s\",\"ticket\":%I64u,\"price\":%.5f,\"ts\":%d}",
      id, ok ? "true" : "false", detail, ticket, price, (int)TimeGMT());
   string sig = HmacSha256(InpSharedSecret, body);
   string envelope = "{\"body\":" + body + ",\"sig\":\"" + sig + "\"}";
   int h = FileOpen(g_dir + id + ".ack.json", FILE_WRITE | FILE_TXT);
   if(h != INVALID_HANDLE) { FileWriteString(h, envelope); FileClose(h); }
   PrintFormat("AEGIS ack %s ok=%s detail=%s", id, ok ? "true" : "false", detail);
  }

//+------------------------------------------------------------------+
//| Local risk gates (defence in depth: independent of Python checks) |
//+------------------------------------------------------------------+
int CountAegisPositions()
  {
   int n = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket > 0 && PositionGetInteger(POSITION_MAGIC) == InpMagic) n++;
     }
   return n;
  }

void RollDailyAnchor()
  {
   MqlDateTime dt;
   TimeToStruct(TimeGMT(), dt);
   if(dt.day_of_year != g_day_of_year)
     {
      g_day_of_year = dt.day_of_year;
      g_day_start_balance = AccountInfoDouble(ACCOUNT_BALANCE);
      g_halted = false;
     }
  }

string LocalRiskVeto(const string symbol, const double volume, const bool is_entry)
  {
   RollDailyAnchor();
   if(g_halted) return "EA locally halted (daily loss cap)";
   if(!is_entry) return "";
   if(volume > InpMaxVolumePerOrder)
      return StringFormat("volume %.2f exceeds local cap %.2f", volume, InpMaxVolumePerOrder);
   if(CountAegisPositions() >= InpMaxOpenPositions)
      return "local max open positions reached";
   double ml = AccountInfoDouble(ACCOUNT_MARGIN_LEVEL);
   if(ml > 0 && ml < InpMinMarginLevelPct)
      return StringFormat("margin level %.0f%% below local floor %.0f%%", ml, InpMinMarginLevelPct);
   double bal = g_day_start_balance;
   if(bal > 0)
     {
      double loss_pct = (bal - AccountInfoDouble(ACCOUNT_BALANCE)) / bal * 100.0;
      if(loss_pct >= InpMaxDailyLossPct)
        {
         g_halted = true;
         return StringFormat("daily loss %.2f%% >= cap — EA halted for the day", loss_pct);
        }
     }
   if(!SymbolInfoInteger(symbol, SYMBOL_TRADE_MODE))
      return "symbol trading disabled";
   long trade_mode = SymbolInfoInteger(symbol, SYMBOL_TRADE_MODE);
   if(trade_mode != SYMBOL_TRADE_MODE_FULL)
      return "symbol not fully tradeable";
   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED))
      return "terminal AutoTrading disabled";
   if(!AccountInfoInteger(ACCOUNT_TRADE_ALLOWED))
      return "account trading disabled (investor login?)";
   return "";
  }

string ValidateStops(const string symbol, const string action,
                     const double price, const double sl, const double tp)
  {
   if(sl <= 0) return "";      // stop optional at EA level; Python enforces its own policy
   double point = SymbolInfoDouble(symbol, SYMBOL_POINT);
   long stops_level = SymbolInfoInteger(symbol, SYMBOL_TRADE_STOPS_LEVEL);
   double min_dist = stops_level * point;
   bool is_buy = StringFind(action, "LONG") >= 0 || StringFind(action, "BUY") >= 0;
   if(is_buy && sl >= price) return "long stop above entry";
   if(!is_buy && sl <= price) return "short stop below entry";
   if(MathAbs(price - sl) < min_dist)
      return StringFormat("stop inside broker stops_level (%d pts)", (int)stops_level);
   if(tp > 0 && MathAbs(price - tp) < min_dist)
      return "target inside broker stops_level";
   return "";
  }

//+------------------------------------------------------------------+
//| Command execution                                                 |
//+------------------------------------------------------------------+
void ExecuteOrder(const string id, const string body)
  {
   string symbol = JsonGetString(body, "symbol");
   string action = JsonGetString(body, "action");
   double volume = JsonGetNumber(body, "volume");
   double entry  = JsonIsNull(body, "entry") ? 0.0 : JsonGetNumber(body, "entry");
   double sl     = JsonIsNull(body, "sl") ? 0.0 : JsonGetNumber(body, "sl");
   double tp     = JsonIsNull(body, "tp") ? 0.0 : JsonGetNumber(body, "tp");
   int    dev    = (int)JsonGetNumber(body, "deviation");
   string comment = JsonGetString(body, "comment");
   double expiry_s = JsonGetNumber(body, "expiry_s");

   if(!SymbolSelect(symbol, true)) { WriteAck(id, false, "unknown symbol"); return; }

   double vol_min  = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MIN);
   double vol_max  = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MAX);
   double vol_step = SymbolInfoDouble(symbol, SYMBOL_VOLUME_STEP);
   volume = MathFloor(volume / vol_step + 1e-9) * vol_step;   // never round UP
   if(volume < vol_min) { WriteAck(id, false, "volume below minimum"); return; }
   if(volume > vol_max) volume = vol_max;

   string veto = LocalRiskVeto(symbol, volume, true);
   if(veto != "") { WriteAck(id, false, veto); return; }

   MqlTick tick;
   if(!SymbolInfoTick(symbol, tick)) { WriteAck(id, false, "no tick"); return; }
   int digits = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);
   sl = (sl > 0) ? NormalizeDouble(sl, digits) : 0.0;
   tp = (tp > 0) ? NormalizeDouble(tp, digits) : 0.0;

   trade.SetExpertMagicNumber(InpMagic);
   trade.SetDeviationInPoints(dev > 0 ? dev : 10);

   bool ok = false;
   double ref_price = 0.0;
   if(action == "OPEN_LONG")
     {
      ref_price = tick.ask;
      string err = ValidateStops(symbol, action, ref_price, sl, tp);
      if(err != "") { WriteAck(id, false, err); return; }
      ok = trade.Buy(volume, symbol, 0.0, sl, tp, comment);
     }
   else if(action == "OPEN_SHORT")
     {
      ref_price = tick.bid;
      string err = ValidateStops(symbol, action, ref_price, sl, tp);
      if(err != "") { WriteAck(id, false, err); return; }
      ok = trade.Sell(volume, symbol, 0.0, sl, tp, comment);
     }
   else if(action == "PLACE_BUY_LIMIT" || action == "PLACE_SELL_LIMIT" ||
           action == "PLACE_BUY_STOP" || action == "PLACE_SELL_STOP")
     {
      if(entry <= 0) { WriteAck(id, false, "pending order requires entry"); return; }
      ref_price = NormalizeDouble(entry, digits);
      string err = ValidateStops(symbol, action, ref_price, sl, tp);
      if(err != "") { WriteAck(id, false, err); return; }
      datetime expiration = (expiry_s > 0) ? (datetime)(TimeGMT() + (int)expiry_s) : 0;
      ENUM_ORDER_TYPE_TIME tif = (expiration > 0) ? ORDER_TIME_SPECIFIED : ORDER_TIME_GTC;
      if(action == "PLACE_BUY_LIMIT")
         ok = trade.BuyLimit(volume, ref_price, symbol, sl, tp, tif, expiration, comment);
      else if(action == "PLACE_SELL_LIMIT")
         ok = trade.SellLimit(volume, ref_price, symbol, sl, tp, tif, expiration, comment);
      else if(action == "PLACE_BUY_STOP")
         ok = trade.BuyStop(volume, ref_price, symbol, sl, tp, tif, expiration, comment);
      else
         ok = trade.SellStop(volume, ref_price, symbol, sl, tp, tif, expiration, comment);
     }
   else
     {
      WriteAck(id, false, "unsupported action " + action);
      return;
     }

   uint retcode = trade.ResultRetcode();
   if(ok && (retcode == TRADE_RETCODE_DONE || retcode == TRADE_RETCODE_PLACED))
      WriteAck(id, true, "DONE", trade.ResultOrder(), trade.ResultPrice());
   else
      WriteAck(id, false, StringFormat("retcode %u: %s", retcode, trade.ResultRetcodeDescription()));
  }

void ExecuteCloseAll(const string id)
  {
   int closed = 0, failed = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
     {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;   // never touch foreign positions
      trade.SetExpertMagicNumber(InpMagic);
      if(trade.PositionClose(ticket)) closed++; else failed++;
     }
   for(int i = OrdersTotal() - 1; i >= 0; i--)
     {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;
      if(OrderGetInteger(ORDER_MAGIC) != InpMagic) continue;
      trade.OrderDelete(ticket);
     }
   WriteAck(id, failed == 0, StringFormat("closed %d, failed %d", closed, failed));
  }

void ExecuteModify(const string id, const string body)
  {
   ulong ticket = (ulong)JsonGetNumber(body, "ticket");
   double sl = JsonIsNull(body, "sl") ? 0.0 : JsonGetNumber(body, "sl");
   double tp = JsonIsNull(body, "tp") ? 0.0 : JsonGetNumber(body, "tp");
   if(!PositionSelectByTicket(ticket)) { WriteAck(id, false, "position not found"); return; }
   if(PositionGetInteger(POSITION_MAGIC) != InpMagic) { WriteAck(id, false, "foreign position"); return; }
   // Fail closed on stop widening: only accept a tighter (more protective) stop.
   double cur_sl = PositionGetDouble(POSITION_SL);
   long ptype = PositionGetInteger(POSITION_TYPE);
   if(cur_sl > 0 && sl > 0)
     {
      bool widens = (ptype == POSITION_TYPE_BUY) ? (sl < cur_sl) : (sl > cur_sl);
      if(widens) { WriteAck(id, false, "stop widening rejected"); return; }
     }
   trade.SetExpertMagicNumber(InpMagic);
   bool ok = trade.PositionModify(ticket, sl, tp);
   WriteAck(id, ok, ok ? "DONE" : trade.ResultRetcodeDescription());
  }

//+------------------------------------------------------------------+
//| Command file processing                                           |
//+------------------------------------------------------------------+
void ProcessCommandFile(const string filename)
  {
   int h = FileOpen(g_dir + filename, FILE_READ | FILE_TXT);
   if(h == INVALID_HANDLE) return;
   string envelope = "";
   while(!FileIsEnding(h)) envelope += FileReadString(h);
   FileClose(h);
   FileDelete(g_dir + filename);        // consume exactly once

   string body = ExtractBody(envelope);
   if(body == "") { Print("AEGIS: malformed command (no body): ", filename); return; }
   string id = JsonGetString(body, "id");
   if(id == "") { Print("AEGIS: command missing id: ", filename); return; }

   // 1. Authentication — fail closed.
   string expected = HmacSha256(InpSharedSecret, body);
   string got = JsonGetString(envelope, "sig");
   if(InpSharedSecret == "" || got != expected)
     { WriteAck(id, false, "authentication failed"); return; }

   // 2. Staleness.
   long ts = (long)JsonGetNumber(body, "ts");
   if(MathAbs((long)TimeGMT() - ts) > InpMaxCommandAgeSec)
     { WriteAck(id, false, "stale command"); return; }

   // 3. Duplicates (persistent across restarts).
   if(SeenId(id)) { WriteAck(id, false, "duplicate command"); return; }
   RememberId(id);

   // 4. Magic number authorization.
   if((long)JsonGetNumber(body, "magic") != InpMagic)
     { WriteAck(id, false, "unauthorized magic number"); return; }

   // 5. Dispatch.
   string cmd = JsonGetString(body, "cmd");
   if(cmd == "order")          ExecuteOrder(id, body);
   else if(cmd == "close_all") ExecuteCloseAll(id);
   else if(cmd == "modify")    ExecuteModify(id, body);
   else WriteAck(id, false, "unknown command " + cmd);
  }

//+------------------------------------------------------------------+
//| Heartbeat monitoring                                              |
//+------------------------------------------------------------------+
void CheckHeartbeat()
  {
   if(InpHeartbeatTimeout <= 0) return;
   int h = FileOpen(g_dir + "heartbeat.json", FILE_READ | FILE_TXT);
   long hb_ts = 0;
   if(h != INVALID_HANDLE)
     {
      string content = "";
      while(!FileIsEnding(h)) content += FileReadString(h);
      FileClose(h);
      string body = ExtractBody(content);
      if(body != "" && JsonGetString(content, "sig") == HmacSha256(InpSharedSecret, body))
         hb_ts = (long)JsonGetNumber(body, "ts");
     }
   if(hb_ts == 0 || (long)TimeGMT() - hb_ts > InpHeartbeatTimeout)
     {
      if(!g_halted)
        {
         g_halted = true;
         Print("AEGIS: Python heartbeat lost — halting new entries (fail closed)");
         if(InpFlattenOnHbLoss) ExecuteCloseAll("hb-loss-" + IntegerToString((int)TimeGMT()));
        }
     }
  }

//+------------------------------------------------------------------+
//| Lifecycle                                                         |
//+------------------------------------------------------------------+
int OnInit()
  {
   if(InpSharedSecret == "")
     {
      Print("AEGIS: FATAL — shared secret not configured. EA will reject all commands (fail closed).");
     }
   trade.SetExpertMagicNumber(InpMagic);
   LoadSeenIds();
   RollDailyAnchor();
   EventSetMillisecondTimer(InpPollMs);
   PrintFormat("AEGIS executor started: magic=%I64d maxVol=%.2f maxPos=%d dailyLossCap=%.1f%%",
               InpMagic, InpMaxVolumePerOrder, InpMaxOpenPositions, InpMaxDailyLossPct);
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   Print("AEGIS executor stopped, reason=", reason);
  }

void OnTimer()
  {
   CheckHeartbeat();
   string filename;
   long h = FileFindFirst(g_dir + "*.cmd.json", filename);
   if(h == INVALID_HANDLE) return;
   do
     {
      ProcessCommandFile(filename);
     }
   while(FileFindNext(h, filename));
   FileFindClose(h);
  }

void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest &request,
                        const MqlTradeResult &result)
  {
   if(trans.type == TRADE_TRANSACTION_DEAL_ADD && request.magic == InpMagic)
      PrintFormat("AEGIS fill: deal=%I64u order=%I64u vol=%.2f price=%.5f",
                  trans.deal, trans.order, trans.volume, trans.price);
  }
//+------------------------------------------------------------------+
