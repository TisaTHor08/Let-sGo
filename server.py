import csv
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sqlite3
import time
import urllib.parse
import urllib.request

DB_PATH = "catalog.db"
CACHE_DIR = "cache"
COMMUNITY_FILE = "community_sets.json"
REBRICKABLE_BASE = "https://cdn.rebrickable.com/media/downloads"

DEFAULT_COMMUNITY_MODELS = [
    {
        "set_num": "MOC-LAB-001",
        "name": "Compacteur Industriel Atelier V2",
        "year": 2025,
        "category": "Industrie & Technique",
        "model_kind": "community",
        "creator_name": "Atelier Briques Lyon",
        "creator_url": "https://rebrickable.com/mocs/",
        "source_name": "Communauté / JSON Local",
        "img_url": "",
        "parts": [
            {
                "part_num": "3001",
                "part_name": "Brick 2 x 4",
                "color_id": 4,
                "color_name": "Red",
                "color_rgb": "B40000",
                "quantity": 18,
                "is_spare": 0,
            },
            {
                "part_num": "3003",
                "part_name": "Brick 2 x 2",
                "color_id": 15,
                "color_name": "White",
                "color_rgb": "FFFFFF",
                "quantity": 12,
                "is_spare": 0,
            },
            {
                "part_num": "32054",
                "part_name": "Technic Pin 3/4",
                "color_id": 14,
                "color_name": "Yellow",
                "color_rgb": "F2CD37",
                "quantity": 8,
                "is_spare": 0,
            },
        ],
    },
    {
        "set_num": "MOC-LAB-002",
        "name": "Navette Cargo Modulaire",
        "year": 2026,
        "category": "Espace & Sci-Fi",
        "model_kind": "community",
        "creator_name": "Camille_MOCs",
        "creator_url": "https://rebrickable.com/mocs/",
        "source_name": "Communauté / JSON Local",
        "img_url": "",
        "parts": [
            {
                "part_num": "3020",
                "part_name": "Plate 2 x 4",
                "color_id": 71,
                "color_name": "Light Bluish Gray",
                "color_rgb": "A0A5A9",
                "quantity": 24,
                "is_spare": 0,
            },
            {
                "part_num": "54200",
                "part_name": "Slope 30 1 x 1 x 2/3",
                "color_id": 42,
                "color_name": "Trans-Light Blue",
                "color_rgb": "AEE9EF",
                "quantity": 10,
                "is_spare": 0,
            },
        ],
    },
]


def normalize_category(theme_name: str, model_kind: str, custom_cat: str = ""):
  if custom_cat:
    return custom_cat
  t = (theme_name or "").lower()
  if any(
      k in t for k in ("technic", "city", "train", "construction", "vehicles")
  ):
    return "Véhicules & Technique"
  if any(k in t for k in ("star wars", "space", "avatar", "botanicals")):
    return "Univers & Décors"
  if any(k in t for k in ("creator", "architecture", "ideas", "classic")):
    return "Création & Architecture"
  return "Communauté & Autres" if model_kind == "community" else "Autres Sets"


def ensure_community_file():
  if not os.path.exists(COMMUNITY_FILE):
    with open(COMMUNITY_FILE, "w", encoding="utf-8") as f:
      json.dump(DEFAULT_COMMUNITY_MODELS, f, ensure_ascii=False, indent=2)


def init_db():
  ensure_community_file()
  conn = sqlite3.connect(DB_PATH)
  conn.execute("PRAGMA journal_mode=WAL;")
  conn.executescript("""
        CREATE TABLE IF NOT EXISTS sets (
            set_num TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            year INTEGER NOT NULL,
            theme_name TEXT,
            category TEXT NOT NULL,
            model_kind TEXT NOT NULL DEFAULT 'official',
            creator_name TEXT NOT NULL,
            creator_url TEXT NOT NULL,
            num_parts INTEGER NOT NULL DEFAULT 0,
            img_url TEXT,
            source_name TEXT NOT NULL,
            source_url TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS set_parts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            set_num TEXT NOT NULL REFERENCES sets(set_num) ON DELETE CASCADE,
            part_num TEXT NOT NULL,
            part_name TEXT NOT NULL,
            color_id INTEGER NOT NULL,
            color_name TEXT NOT NULL,
            color_rgb TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            is_spare INTEGER NOT NULL DEFAULT 0,
            img_url TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_sets_category ON sets(category);
        CREATE INDEX IF NOT EXISTS idx_sets_kind ON sets(model_kind);
        CREATE INDEX IF NOT EXISTS idx_set_parts_set_num ON set_parts(set_num);
    """)
  conn.commit()
  conn.close()


def download_if_needed(filename: str, progress_cb=None):
  os.makedirs(CACHE_DIR, exist_ok=True)
  local_path = os.path.join(CACHE_DIR, filename)
  if os.path.exists(local_path) and (
      time.time() - os.path.getmtime(local_path) < 86400
  ):
    return local_path

  url = f"{REBRICKABLE_BASE}/{filename}"
  if progress_cb:
    progress_cb({"type": "status", "message": f"Téléchargement {filename}..."})
  req = urllib.request.Request(
      url, headers={"User-Agent": "OpenSourceLegoCatalog/2.0"}
  )
  with urllib.request.urlopen(req, timeout=120) as resp, open(
      local_path, "wb"
  ) as out:
    while True:
      chunk = resp.read(65536)
      if not chunk:
        break
      out.write(chunk)
  return local_path


def read_csv_gz(filename: str, progress_cb=None):
  path = download_if_needed(filename, progress_cb)
  with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
    yield from csv.DictReader(f)


def upsert_set_with_parts(conn, s_dict: dict, parts_list: list):
  conn.execute(
      """
        INSERT INTO sets (
            set_num, name, year, theme_name, category, model_kind,
            creator_name, creator_url, num_parts, img_url,
            source_name, source_url, fetched_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(set_num) DO UPDATE SET
            name=excluded.name,
            year=excluded.year,
            theme_name=excluded.theme_name,
            category=excluded.category,
            model_kind=excluded.model_kind,
            creator_name=excluded.creator_name,
            creator_url=excluded.creator_url,
            num_parts=excluded.num_parts,
            img_url=excluded.img_url,
            source_name=excluded.source_name,
            source_url=excluded.source_url,
            fetched_at=excluded.fetched_at
    """,
      (
          s_dict["set_num"],
          s_dict["name"],
          s_dict["year"],
          s_dict["theme_name"],
          s_dict["category"],
          s_dict["model_kind"],
          s_dict["creator_name"],
          s_dict["creator_url"],
          s_dict["num_parts"],
          s_dict["img_url"],
          s_dict["source_name"],
          s_dict["source_url"],
          s_dict["fetched_at"],
      ),
  )
  conn.execute("DELETE FROM set_parts WHERE set_num = ?", (s_dict["set_num"],))
  conn.executemany(
      """
        INSERT INTO set_parts (
            set_num, part_num, part_name, color_id, color_name,
            color_rgb, quantity, is_spare, img_url
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
      [
          (
              s_dict["set_num"],
              p["part_num"],
              p["part_name"],
              p["color_id"],
              p["color_name"],
              p["color_rgb"],
              p["quantity"],
              p.get("is_spare", 0),
              p.get("img_url", ""),
          )
          for p in parts_list
      ],
  )


def stream_scrape(
    limit: int, min_year: int, query: str, kind_filter: str, send_event
):
  start_ts = time.time()
  now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
  q_lower = query.strip().lower()
  items_to_emit = []

  # 1. Modèles communautaires / custom depuis community_sets.json
  if kind_filter in ("all", "community"):
    ensure_community_file()
    with open(COMMUNITY_FILE, "r", encoding="utf-8") as f:
      comm_data = json.load(f)
    for m in comm_data:
      year = int(m.get("year") or 2025)
      if year < min_year:
        continue
      if (
          q_lower
          and q_lower not in m["name"].lower()
          and q_lower not in m["set_num"].lower()
          and q_lower not in (m.get("creator_name") or "").lower()
      ):
        continue
      parts_list = m.get("parts", [])
      total_q = sum(
          int(p.get("quantity", 1)) for p in parts_list if not p.get("is_spare")
      )
      cat = normalize_category(
          m.get("theme_name", ""), "community", m.get("category", "")
      )
      creator_url = m.get("creator_url") or "https://rebrickable.com/mocs/"
      s_obj = {
          "set_num": m["set_num"],
          "name": m["name"],
          "year": year,
          "theme_name": m.get("theme_name") or cat,
          "category": cat,
          "model_kind": "community",
          "creator_name": m.get("creator_name") or "Créateur Communauté",
          "creator_url": creator_url,
          "num_parts": int(m.get("num_parts") or total_q),
          "img_url": m.get("img_url") or "",
          "source_name": m.get("source_name") or "Communauté",
          "source_url": creator_url,
          "fetched_at": now_iso,
      }
      items_to_emit.append((s_obj, parts_list))

  # 2. Sets officiels depuis Rebrickable CSV
  if kind_filter in ("all", "official") and len(items_to_emit) < limit:
    send_event({
        "type": "status",
        "message": "Chargement des catalogues officiels Rebrickable...",
    })
    themes = {
        r["id"]: r["name"] for r in read_csv_gz("themes.csv.gz", send_event)
    }
    colors = {
        int(r["id"]): {"name": r["name"], "rgb": r["rgb"]}
        for r in read_csv_gz("colors.csv.gz", send_event)
    }
    parts_meta = {
        r["part_num"]: r["name"] for r in read_csv_gz("parts.csv.gz", send_event)
    }

    selected_sets = {}
    for r in read_csv_gz("sets.csv.gz", send_event):
      year = int(r["year"] or 0)
      num_parts = int(r["num_parts"] or 0)
      if year < min_year or num_parts <= 0:
        continue
      if (
          q_lower
          and q_lower not in r["name"].lower()
          and q_lower not in r["set_num"].lower()
      ):
        continue
      selected_sets[r["set_num"]] = r
      if len(items_to_emit) + len(selected_sets) >= limit:
        break

    if selected_sets:
      inv_to_set = {}
      latest_inv_ver = {}
      for r in read_csv_gz("inventories.csv.gz", send_event):
        s_num = r["set_num"]
        if s_num in selected_sets:
          ver = int(r["version"] or 1)
          if s_num not in latest_inv_ver or ver >= latest_inv_ver[s_num][0]:
            latest_inv_ver[s_num] = (ver, r["id"])
      for s_num, (_, inv_id) in latest_inv_ver.items():
        inv_to_set[inv_id] = s_num

      parts_by_set = {s_num: [] for s_num in selected_sets}
      for r in read_csv_gz("inventory_parts.csv.gz", send_event):
        s_num = inv_to_set.get(r["inventory_id"])
        if not s_num:
          continue
        c_id = int(r["color_id"])
        c_info = colors.get(c_id, {"name": "Inconnue", "rgb": "CCCCCC"})
        p_num = r["part_num"]
        parts_by_set[s_num].append({
            "part_num": p_num,
            "part_name": parts_meta.get(p_num, p_num),
            "color_id": c_id,
            "color_name": c_info["name"],
            "color_rgb": c_info["rgb"],
            "quantity": int(r["quantity"] or 1),
            "is_spare": 1 if r.get("is_spare") == "t" else 0,
            "img_url": r.get("img_url") or "",
        })

      for s_num, s_row in selected_sets.items():
        theme_name = themes.get(s_row["theme_id"], "Officiel")
        cat = normalize_category(theme_name, "official")
        rb_url = f"https://rebrickable.com/sets/{urllib.parse.quote(s_num)}/"
        s_obj = {
            "set_num": s_num,
            "name": s_row["name"],
            "year": int(s_row["year"]),
            "theme_name": theme_name,
            "category": cat,
            "model_kind": "official",
            "creator_name": "Catalogue Officiel LEGO",
            "creator_url": rb_url,
            "num_parts": int(s_row["num_parts"]),
            "img_url": s_row.get("img_url") or "",
            "source_name": "Rebrickable CSV",
            "source_url": rb_url,
            "fetched_at": now_iso,
        }
        items_to_emit.append((s_obj, parts_by_set.get(s_num, [])))

  conn = sqlite3.connect(DB_PATH)
  total = len(items_to_emit)
  for idx, (s_obj, p_list) in enumerate(items_to_emit, start=1):
    upsert_set_with_parts(conn, s_obj, p_list)
    conn.commit()
    send_event({
        "type": "set",
        "progress": {"current": idx, "total": total},
        "set": s_obj,
    })
    time.sleep(0.025)
  conn.close()

  elapsed = round(time.time() - start_ts, 1)
  send_event({
      "type": "done",
      "count": total,
      "message": f"Terminé : {total} modèle(s) synchronisé(s) en {elapsed}s.",
  })


class AppHandler(BaseHTTPRequestHandler):

  def log_message(self, format, *args):
    pass

  def _json(self, payload, status=200):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    self.send_response(status)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)

  def do_GET(self):
    parsed = urllib.parse.urlparse(self.path)
    path = parsed.path
    qs = urllib.parse.parse_qs(parsed.query)

    if path == "/":
      with open("index.html", "rb") as f:
        html = f.read()
      self.send_response(200)
      self.send_header("Content-Type", "text/html; charset=utf-8")
      self.send_header("Content-Length", str(len(html)))
      self.end_headers()
      self.wfile.write(html)
      return

    if path == "/api/sets":
      conn = sqlite3.connect(DB_PATH)
      conn.row_factory = sqlite3.Row
      rows = conn.execute(
          "SELECT * FROM sets ORDER BY year DESC, set_num ASC"
      ).fetchall()
      conn.close()
      self._json([dict(r) for r in rows])
      return

    if path.startswith("/api/sets/") and path.endswith("/parts"):
      set_num = urllib.parse.unquote(path[len("/api/sets/") : -len("/parts")])
      conn = sqlite3.connect(DB_PATH)
      conn.row_factory = sqlite3.Row
      s_row = conn.execute(
          "SELECT * FROM sets WHERE set_num = ?", (set_num,)
      ).fetchone()
      p_rows = conn.execute(
          "SELECT * FROM set_parts WHERE set_num = ? ORDER BY is_spare ASC,"
          " quantity DESC, part_name ASC",
          (set_num,),
      ).fetchall()
      conn.close()
      if not s_row:
        self._json({"error": "Modèle introuvable"}, 404)
        return
      self._json({"set": dict(s_row), "parts": [dict(r) for r in p_rows]})
      return

    if path == "/api/scrape":
      limit = min(int(qs.get("limit", ["30"])[0]), 500)
      min_year = int(qs.get("min_year", ["2022"])[0])
      query = qs.get("q", [""])[0]
      kind = qs.get("kind", ["all"])[0]

      self.send_response(200)
      self.send_header("Content-Type", "text/event-stream; charset=utf-8")
      self.send_header("Cache-Control", "no-cache")
      self.send_header("Connection", "keep-alive")
      self.end_headers()

      def send_event(obj):
        msg = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
        self.wfile.write(msg)
        self.wfile.flush()

      try:
        stream_scrape(limit, min_year, query, kind, send_event)
      except Exception as e:
        send_event({"type": "error", "message": str(e)})
      return

    self.send_error(404)


if __name__ == "__main__":
  init_db()
  server = ThreadingHTTPServer(("127.0.0.1", 8080), AppHandler)
  print("Marketplace catalogue disponible sur http://127.0.0.1:8080")
  server.serve_forever()